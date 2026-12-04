"""Visão computacional híbrida (Rosto + Movimento) com filtro One-Euro para seguimento ocular."""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from agente_olhos.config import VisionConfig
from agente_olhos.ws_transport import WebSocketClosed, connect_ws


logger = logging.getLogger("agente_olhos.vision")


def _alpha_for_cutoff(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
    return 1.0 / (1.0 + tau / max(1e-4, dt))


class OneEuroFilter:
    """Filtro One-Euro de baixa latência para eliminar tremura mantendo resposta rápida."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.45, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, t: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = t
            return value

        dt = max(1e-4, t - self._t_prev)
        self._t_prev = t

        dx = (value - self._x_prev) / dt
        a_d = _alpha_for_cutoff(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _alpha_for_cutoff(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat


def find_haar_cascade_path(filename: str = "haarcascade_frontalface_default.xml") -> str | None:
    """Localiza o ficheiro Haar Cascade em cv2.data ou caminhos padrão Linux/Debian."""
    candidates: list[Path] = []
    cv2_data = getattr(cv2, "data", None)
    if cv2_data is not None and getattr(cv2_data, "haarcascades", None):
        candidates.append(Path(cv2_data.haarcascades) / filename)

    candidates.extend(
        [
            Path("/usr/share/opencv4/haarcascades") / filename,
            Path("/usr/share/opencv/haarcascades") / filename,
            Path("/usr/local/share/opencv4/haarcascades") / filename,
        ]
    )

    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def find_v4l_by_id(camera_name: str) -> list[str]:
    """Devolve caminhos persistentes em /dev/v4l/by-id/ associados à câmara alvo."""
    candidates = sorted(glob.glob("/dev/v4l/by-id/*"))
    tokens = [tok.lower() for tok in re.split(r"\s+", camera_name.strip()) if len(tok) >= 3]
    matched = [
        p
        for p in candidates
        if "video-index0" in p and any(tok in p.lower() for tok in tokens)
    ]
    if matched:
        return matched
    return [p for p in candidates if "video-index0" in p]


def find_v4l_indices_by_name(camera_name: str) -> list[int]:
    """Consulta 'v4l2-ctl --list-devices' para obter os índices /dev/videoN da câmara."""
    indices: list[int] = []
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "--list-devices"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        block_match = False
        for line in out.splitlines():
            if not line.startswith("\t") and line.strip():
                block_match = camera_name.lower() in line.lower()
            elif line.startswith("\t") and block_match:
                m = re.search(r"/dev/video(\d+)$", line.strip())
                if m:
                    indices.append(int(m.group(1)))
    except Exception:
        pass
    return indices


def _try_open_capture(source: str | int, backend: int | None) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(source) if backend is None else cv2.VideoCapture(source, backend)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ret, frame = cap.read()
        if ret and frame is not None:
            return cap
    cap.release()
    return None


def open_camera(config: VisionConfig) -> tuple[cv2.VideoCapture | None, str]:
    """Abre a câmara de forma resiliente: índice explícito -> by-id -> v4l2-ctl -> fallbacks."""
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else None

    if config.camera_index is not None:
        cap = _try_open_capture(config.camera_index, backend) or _try_open_capture(
            config.camera_index, None
        )
        if cap is not None:
            return cap, f"índice {config.camera_index}"

    if sys.platform.startswith("linux"):
        for by_id in find_v4l_by_id(config.camera_name):
            cap = _try_open_capture(by_id, backend)
            if cap is not None:
                return cap, by_id

        name_indices = find_v4l_indices_by_name(config.camera_name)
    else:
        name_indices = []

    attempts: list[int] = []
    for idx in name_indices + [0, 1, 2, 8, 9]:
        if idx not in attempts:
            attempts.append(idx)

    for idx in attempts:
        if sys.platform.startswith("linux") and not os.path.exists(f"/dev/video{idx}"):
            continue
        cap = _try_open_capture(idx, backend) or _try_open_capture(idx, None)
        if cap is not None:
            return cap, f"/dev/video{idx}" if sys.platform.startswith("linux") else f"câmara {idx}"

    return None, "nenhum dispositivo disponível"


@dataclass(slots=True)
class TrackingResult:
    x: float
    y: float
    method: str  # "face" | "motion" | "idle"
    detected: bool
    bbox: tuple[int, int, int, int] | None = None


class VisualTracker:
    """Estimador de direção do olhar com deteção facial, fallback de movimento e suavização."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        self._bg_model: np.ndarray | None = None
        self._x_smooth = 0.0
        self._y_smooth = 0.0
        self._last_sent_x = 0.0
        self._last_sent_y = 0.0
        self._last_target_time = time.monotonic()
        self._last_face_time = -999.0

        self._filter_x = OneEuroFilter(
            min_cutoff=config.one_euro_min_cutoff, beta=config.one_euro_beta
        )
        self._filter_y = OneEuroFilter(
            min_cutoff=config.one_euro_min_cutoff, beta=config.one_euro_beta
        )

        self._face_cascade: cv2.CascadeClassifier | None = None
        if config.mode in ("face", "hybrid"):
            cascade_cls = getattr(cv2, "CascadeClassifier", None)
            cascade_path = find_haar_cascade_path() if cascade_cls is not None else None
            if cascade_cls is not None and cascade_path:
                loaded = cascade_cls(cascade_path)
                if not loaded.empty():
                    self._face_cascade = loaded
                else:
                    logger.warning("Haar cascade vazio em %s; a usar movimento.", cascade_path)
            else:
                logger.warning("CascadeClassifier/Haar indisponível; a usar deteção por movimento.")

    def reset_background(self) -> None:
        self._bg_model = None

    def _detect_face(self, gray: np.ndarray) -> tuple[int, int, int, int] | None:
        if self._face_cascade is None:
            return None
        eq = cv2.equalizeHist(gray)
        faces = self._face_cascade.detectMultiScale(
            eq, scaleFactor=1.18, minNeighbors=5, minSize=(36, 36)
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
        return int(x), int(y), int(w), int(h)

    def _detect_motion(self, gray_blur: np.ndarray) -> tuple[int, int, int, int] | None:
        if self._bg_model is None:
            self._bg_model = gray_blur.astype(np.float32)
            return None

        bg_uint8 = cv2.convertScaleAbs(self._bg_model)
        delta = cv2.absdiff(bg_uint8, gray_blur)
        _, thresh = cv2.threshold(
            delta, self.config.motion_threshold, 255, cv2.THRESH_BINARY
        )
        thresh = cv2.dilate(thresh, None, iterations=2)
        cv2.accumulateWeighted(gray_blur, self._bg_model, 0.08)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.config.motion_min_area:
            return None
        x, y, w, h = cv2.boundingRect(largest)
        return int(x), int(y), int(w), int(h)

    def process_frame(
        self, frame_bgr: np.ndarray, now: float | None = None
    ) -> TrackingResult:
        t = time.monotonic() if now is None else now
        work = cv2.flip(frame_bgr, 1) if self.config.mirror else frame_bgr
        small = cv2.resize(
            work, (self.config.analysis_width, self.config.analysis_height)
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (13, 13), 0)

        bbox: tuple[int, int, int, int] | None = None
        method = "idle"

        if self.config.mode in ("face", "hybrid"):
            bbox = self._detect_face(gray)
            if bbox is not None:
                method = "face"
                self._last_face_time = t

        if self.config.mode in ("motion", "hybrid"):
            # Atualiza o fundo sempre para evitar saltos ao mudar de modo
            motion_bbox = self._detect_motion(gray_blur)
            face_recently_seen = (t - self._last_face_time) < self.config.face_hold_seconds
            if bbox is None and not face_recently_seen and motion_bbox is not None:
                bbox = motion_bbox
                method = "motion"

        if bbox is not None:
            bx, by, bw, bh = bbox
            cx = bx + bw / 2.0
            cy = by + bh / 2.0
            target_x = max(-1.0, min(1.0, (cx / self.config.analysis_width) * 2.0 - 1.0))
            target_y = max(-1.0, min(1.0, (cy / self.config.analysis_height) * 2.0 - 1.0))
            self._last_target_time = t
            detected = True
        else:
            detected = False
            if (t - self._last_target_time) >= self.config.target_lost_timeout:
                target_x, target_y = 0.0, 0.0
                method = "idle"
            else:
                target_x, target_y = self._x_smooth, self._y_smooth

        if self.config.use_one_euro:
            sx = self._filter_x.filter(target_x, t)
            sy = self._filter_y.filter(target_y, t)
        else:
            alpha = self.config.smoothing_alpha
            sx = self._x_smooth + alpha * (target_x - self._x_smooth)
            sy = self._y_smooth + alpha * (target_y - self._y_smooth)

        self._x_smooth = max(-1.0, min(1.0, sx))
        self._y_smooth = max(-1.0, min(1.0, sy))

        # Deadband para reduzir ruído microscópico
        if (
            abs(self._x_smooth - self._last_sent_x) < self.config.deadband
            and abs(self._y_smooth - self._last_sent_y) < self.config.deadband
        ):
            out_x, out_y = self._last_sent_x, self._last_sent_y
        else:
            out_x, out_y = self._x_smooth, self._y_smooth
            self._last_sent_x, self._last_sent_y = out_x, out_y

        return TrackingResult(
            x=round(out_x, 4),
            y=round(out_y, 4),
            method=method,
            detected=detected,
            bbox=bbox,
        )


def draw_preview_overlay(
    frame_bgr: np.ndarray, result: TrackingResult, config: VisionConfig
) -> np.ndarray:
    view = cv2.flip(frame_bgr, 1) if config.mirror else frame_bgr.copy()
    vh, vw = view.shape[:2]

    if result.bbox is not None:
        sx = vw / config.analysis_width
        sy = vh / config.analysis_height
        bx, by, bw, bh = result.bbox
        x1, y1 = int(bx * sx), int(by * sy)
        x2, y2 = int((bx + bw) * sx), int((by + bh) * sy)
        color = (52, 211, 153) if result.method == "face" else (56, 189, 248)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)

    gx = int(((result.x + 1.0) * 0.5) * vw)
    gy = int(((result.y + 1.0) * 0.5) * vh)
    cv2.drawMarker(view, (gx, gy), (250, 204, 21), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(
        view,
        f"{result.method.upper()} ({result.x:+.2f}, {result.y:+.2f})",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (248, 250, 252),
        2,
    )
    return view


async def run_tracker(
    config: VisionConfig,
    ws_url: str,
    *,
    source_name: str = "usb",
    preview: bool = False,
) -> None:
    """Loop principal de rastreamento com reconexão automática de câmara e WebSocket."""
    cap, origin = open_camera(config)
    if cap is None:
        logger.error("Não foi possível abrir nenhuma câmara (%s).", origin)
        return

    logger.info("Câmara ativa: %s (modo=%s)", origin, config.mode)
    tracker = VisualTracker(config)
    last_send = 0.0
    last_sent_pos = (0.0, 0.0)

    try:
        while True:
            try:
                async with connect_ws(ws_url) as ws:
                    logger.info("Ligado aos olhos em %s", ws_url)
                    while True:
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            logger.warning("Falha ao ler frame; a reabrir câmara...")
                            cap.release()
                            await asyncio.sleep(0.5)
                            cap, origin = open_camera(config)
                            tracker.reset_background()
                            if cap is None:
                                await asyncio.sleep(1.5)
                                continue
                            logger.info("Câmara reaberta: %s", origin)
                            continue

                        now = time.monotonic()
                        result = tracker.process_frame(frame, now=now)
                        moved = (
                            abs(result.x - last_sent_pos[0]) >= 0.005
                            or abs(result.y - last_sent_pos[1]) >= 0.005
                        )

                        if now - last_send >= config.send_interval and (result.detected or moved):
                            await ws.send(
                                json.dumps(
                                    {
                                        "type": "look",
                                        "x": result.x,
                                        "y": result.y,
                                        "origem": f"{source_name}:{result.method}",
                                    }
                                )
                            )
                            last_send = now
                            last_sent_pos = (result.x, result.y)

                        if preview:
                            view = draw_preview_overlay(frame, result, config)
                            cv2.imshow(f"Agente Olhos - {source_name}", view)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                return

                        await asyncio.sleep(0.005)
            except (OSError, ConnectionError, TimeoutError, WebSocketClosed) as exc:
                logger.warning("WebSocket indisponível (%s). A tentar em 1.5s...", exc)
                await asyncio.sleep(1.5)
    finally:
        if cap is not None:
            cap.release()
        if preview:
            cv2.destroyAllWindows()

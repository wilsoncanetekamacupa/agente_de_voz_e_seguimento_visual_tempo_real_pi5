"""Protocolo WebSocket/HTTP e máquina de estados partilhada dos olhos."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


VALID_STATES: frozenset[str] = frozenset(
    {
        "espera",
        "ouvindo",
        "pensando",
        "falando",
        "feliz",
        "surpreso",
        "erro",
        "dormindo",
    }
)

VALID_THEMES: frozenset[str] = frozenset({"minion", "cyber", "oled"})


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(slots=True)
class EyeState:
    estado: str = "espera"
    fala: str = ""
    x: float = 0.0
    y: float = 0.0
    nivel: float = 0.0
    tema: str = "minion"
    origem: str = ""
    clientes_ativos: int = 0
    updated_at: float = field(default_factory=time.time)

    def to_snapshot(self) -> dict[str, Any]:
        data = asdict(self)
        data["type"] = "snapshot"
        return data


def _coerce_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if f != f:  # NaN check
        return None
    return f


def normalize_and_apply(state: EyeState, raw: dict[str, Any]) -> dict[str, Any] | None:
    """Valida, sanitiza e aplica uma mensagem recebida ao estado global dos olhos."""
    if not isinstance(raw, dict):
        return None

    out: dict[str, Any] = {}

    msg_type = raw.get("type")
    if isinstance(msg_type, str) and msg_type.strip():
        out["type"] = msg_type.strip()[:32]

    origem = raw.get("origem")
    if isinstance(origem, str) and origem.strip():
        clean_origem = origem.strip()[:32]
        state.origem = clean_origem
        out["origem"] = clean_origem

    raw_x = _coerce_float(raw.get("x"))
    if raw_x is not None:
        clamped_x = round(clamp(raw_x, -1.0, 1.0), 4)
        state.x = clamped_x
        out["x"] = clamped_x

    raw_y = _coerce_float(raw.get("y"))
    if raw_y is not None:
        clamped_y = round(clamp(raw_y, -1.0, 1.0), 4)
        state.y = clamped_y
        out["y"] = clamped_y

    raw_nivel = _coerce_float(raw.get("nivel"))
    if raw_nivel is not None:
        clamped_nivel = round(clamp(raw_nivel, 0.0, 1.0), 3)
        state.nivel = clamped_nivel
        out["nivel"] = clamped_nivel

    estado = raw.get("estado")
    if isinstance(estado, str):
        clean_estado = estado.strip().lower()
        if clean_estado in VALID_STATES:
            state.estado = clean_estado
            out["estado"] = clean_estado
            if clean_estado in ("espera", "dormindo") and "nivel" not in out:
                state.nivel = 0.0
                out["nivel"] = 0.0

    tema = raw.get("tema")
    if isinstance(tema, str):
        clean_tema = tema.strip().lower()
        if clean_tema in VALID_THEMES:
            state.tema = clean_tema
            out["tema"] = clean_tema

    fala = raw.get("fala")
    if isinstance(fala, str):
        clean_fala = fala.strip()[:600]
        state.fala = clean_fala
        out["fala"] = clean_fala

    if raw.get("piscar") is True:
        out["piscar"] = True

    if isinstance(raw.get("pergunta"), str) and raw["pergunta"].strip():
        out["pergunta"] = raw["pergunta"].strip()[:1000]

    if not out:
        return None

    state.updated_at = time.time()
    out["ts"] = round(state.updated_at, 3)
    return out

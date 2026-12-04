"""Pipeline de áudio e voz: VAD adaptativo com pre-roll, Whisper, Ollama streaming e Piper TTS."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import requests

from agente_olhos.config import AppConfig, VoiceConfig
from agente_olhos.llm import OllamaClient, sanitize_for_speech, split_complete_sentences
from agente_olhos.ws_transport import WebSocketClosed, connect_ws


logger = logging.getLogger("agente_olhos.voice")

_PIPER_VOICE_CACHE: dict[str, Any] = {}
_PIPER_VOICE_LOCK = threading.Lock()


def compute_rms_int16(chunk: bytes) -> float:
    """Calcula a amplitude RMS de um bloco PCM S16_LE."""
    if not chunk or len(chunk) < 2:
        return 0.0
    samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


class AdaptiveNoiseFloor:
    """Estima continuamente o ruído ambiente para ajustar o limiar de deteção de voz."""

    def __init__(
        self,
        min_rms: float = 750.0,
        multiplier: float = 2.6,
        alpha: float = 0.08,
        enabled: bool = True,
    ) -> None:
        self.min_rms = min_rms
        self.multiplier = multiplier
        self.alpha = alpha
        self.enabled = enabled
        self._ambient_rms: float | None = None

    @property
    def threshold(self) -> float:
        if not self.enabled or self._ambient_rms is None:
            return self.min_rms
        return max(self.min_rms, self._ambient_rms * self.multiplier)

    def update_silence(self, rms: float) -> None:
        if not self.enabled:
            return
        if self._ambient_rms is None:
            self._ambient_rms = rms
        else:
            self._ambient_rms = (1.0 - self.alpha) * self._ambient_rms + self.alpha * rms


def collect_speech_from_chunks(
    chunks: Iterable[bytes],
    *,
    sample_rate: int = 16000,
    block_duration: float = 0.15,
    max_seconds: float = 12.0,
    silence_seconds: float = 1.0,
    preroll_seconds: float = 0.45,
    min_speech_seconds: float = 0.35,
    noise_floor: AdaptiveNoiseFloor | None = None,
    on_rms: Callable[[float], None] | None = None,
) -> bytes | None:
    """Captura um segmento de fala com pre-roll e corte por silêncio a partir de blocos PCM."""
    preroll_count = max(1, int(round(preroll_seconds / block_duration)))
    preroll: deque[bytes] = deque(maxlen=preroll_count)
    nf = noise_floor or AdaptiveNoiseFloor()

    frames = bytearray()
    speaking = False
    silence_acc = 0.0
    total_time = 0.0
    speech_time = 0.0

    for chunk in chunks:
        if total_time >= max_seconds:
            break
        if not chunk:
            continue

        total_time += block_duration
        rms = compute_rms_int16(chunk)
        if on_rms is not None:
            on_rms(rms)

        if rms >= nf.threshold:
            if not speaking:
                speaking = True
                for pre in preroll:
                    frames.extend(pre)
                preroll.clear()
            silence_acc = 0.0
            speech_time += block_duration
            frames.extend(chunk)
        elif speaking:
            silence_acc += block_duration
            frames.extend(chunk)
            if silence_acc >= silence_seconds:
                break
        else:
            nf.update_silence(rms)
            preroll.append(chunk)

    min_bytes = int(sample_rate * 2 * min_speech_seconds)
    if not speaking or speech_time < block_duration or len(frames) < min_bytes:
        return None
    return bytes(frames)


def record_speech_wav(
    config: VoiceConfig,
    noise_floor: AdaptiveNoiseFloor | None = None,
    on_rms: Callable[[float], None] | None = None,
    *,
    drain_seconds: float = 0.0,
    stop_event: threading.Event | None = None,
) -> str | None:
    """Grava fala do microfone ALSA e devolve o caminho de um WAV temporário (ou None)."""
    block_dur = 0.15
    block_samples = int(config.sample_rate * block_dur)
    bytes_per_block = block_samples * 2

    cmd = [
        "arecord",
        "-q",
        "-D",
        config.mic_device,
        "-f",
        "S16_LE",
        "-r",
        str(config.sample_rate),
        "-c",
        "1",
        "-t",
        "raw",
    ]

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise RuntimeError("Comando 'arecord' não encontrado no sistema.") from exc

    def _chunk_iter() -> Iterable[bytes]:
        assert proc.stdout is not None
        drain_chunks = max(0, int(math.ceil(drain_seconds / block_dur)))
        for _ in range(drain_chunks):
            if stop_event is not None and stop_event.is_set():
                return
            if len(proc.stdout.read(bytes_per_block)) < bytes_per_block:
                return
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            data = proc.stdout.read(bytes_per_block)
            if not data or len(data) < bytes_per_block:
                break
            yield data

    try:
        pcm = collect_speech_from_chunks(
            _chunk_iter(),
            sample_rate=config.sample_rate,
            block_duration=block_dur,
            max_seconds=config.max_record_seconds,
            silence_seconds=config.silence_seconds,
            preroll_seconds=config.preroll_seconds,
            noise_floor=noise_floor,
            on_rms=on_rms,
        )
    finally:
        terminated_by_us = proc.poll() is None
        if terminated_by_us:
            proc.terminate()
        try:
            return_code = proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            return_code = proc.wait()
        if (
            return_code != 0
            and not terminated_by_us
            and not (stop_event is not None and stop_event.is_set())
        ):
            raise subprocess.CalledProcessError(return_code, proc.args)

    if pcm is None:
        return None

    wav_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(config.sample_rate)
            wf.writeframes(pcm)

        return wav_path
    except Exception:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)
        raise


def load_whisper_model(config: VoiceConfig) -> Any:
    """Carrega o modelo faster-whisper sob demanda."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("OMP_NUM_THREADS", str(config.whisper_threads))

    from faster_whisper import WhisperModel  # import lazy para facilitar testes sem ML deps

    return WhisperModel(
        config.whisper_model,
        device="cpu",
        compute_type=config.whisper_compute_type,
        cpu_threads=config.whisper_threads,
    )


_HALLUCINATION_EXACT = frozenset(
    {
        "legendas pela comunidade",
        "legendado por",
        "subtitles by",
        "obrigado por assistir",
        "inscreva-se no canal",
    }
)


def preprocess_audio_for_whisper(
    audio: np.ndarray, *, normalize: bool = True, target_peak: float = 0.85, max_gain: float = 12.0
) -> np.ndarray:
    """Remove offset DC e normaliza ganho para melhorar reconhecimento em microfones de mesa."""
    if audio.size == 0:
        return audio
    centered = audio - float(np.mean(audio))
    if not normalize:
        return centered.astype(np.float32)
    peak = float(np.max(np.abs(centered)))
    if peak > 0.008:
        gain = min(max_gain, target_peak / peak)
        centered = centered * gain
    return np.clip(centered, -1.0, 1.0).astype(np.float32)


def transcribe_wav(
    model: Any,
    wav_path: str,
    language: str = "pt",
    *,
    beam_size: int = 3,
    initial_prompt: str | None = None,
    normalize_audio: bool = True,
) -> str:
    """Transcreve um ficheiro WAV com pré-processamento de áudio e remove o ficheiro temporário."""
    try:
        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        audio = preprocess_audio_for_whisper(audio, normalize=normalize_audio)

        kwargs: dict[str, Any] = {
            "language": language,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 450, "speech_pad_ms": 250},
            "beam_size": max(1, beam_size),
            "best_of": max(1, beam_size),
            "temperature": 0.0,
            "condition_on_previous_text": False,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt

        segments, _ = model.transcribe(audio, **kwargs)
        texto = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        clean_low = texto.lower().strip(" .!?,;:")
        if len(clean_low) < 2 or clean_low in _HALLUCINATION_EXACT:
            return ""
        return texto
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def extract_wav_envelope(wav_path: str, fps: float = 15.0) -> list[float]:
    """Extrai um envelope normalizado [0, 1] do WAV para sincronizar o brilho dos olhos."""
    try:
        with wave.open(wav_path, "rb") as wf:
            rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if not raw or rate <= 0:
            return []
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        step = max(1, int(rate / fps))
        levels: list[float] = []
        for idx in range(0, len(samples), step):
            seg = samples[idx : idx + step]
            rms = float(np.sqrt(np.mean(seg * seg)))
            levels.append(round(min(1.0, rms / 9000.0), 3))
        return levels
    except (OSError, wave.Error):
        return []


def _get_piper_voice(model_path: str) -> Any | None:
    """Carrega uma voz Piper uma vez e reutiliza-a entre frases."""
    try:
        from piper_tts import PiperVoice
    except ModuleNotFoundError as exc:
        if exc.name != "piper_tts":
            raise
        return None

    cache_key = str(Path(model_path).resolve())
    with _PIPER_VOICE_LOCK:
        voice = _PIPER_VOICE_CACHE.get(cache_key)
        if voice is None:
            voice = PiperVoice.load(cache_key)
            _PIPER_VOICE_CACHE[cache_key] = voice
            logger.info("Voz Piper carregada e mantida em memória: %s", cache_key)
        return voice


def speak_text(
    text: str,
    config: VoiceConfig,
    on_level: Callable[[float], None] | None = None,
    *,
    stop_event: threading.Event | None = None,
) -> None:
    """Sintetiza texto com Piper (ou espeak-ng de fallback) e reproduz via aplay."""
    clean = sanitize_for_speech(text)
    if not clean:
        return

    if stop_event is not None and stop_event.is_set():
        return

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_wav = tmp.name

    try:
        synthesis_started = time.perf_counter()
        piper_exists = Path(config.piper_bin).is_file() or shutil.which(config.piper_bin)
        model_exists = Path(config.piper_model).is_file()

        voice = _get_piper_voice(config.piper_model) if model_exists else None
        if voice is not None:
            with wave.open(out_wav, "wb") as wav_file:
                voice.synthesize_wav(clean, wav_file)
        elif piper_exists and model_exists:
            subprocess.run(
                [config.piper_bin, "--model", config.piper_model, "--output_file", out_wav],
                input=clean.encode("utf-8"),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            espeak = shutil.which("espeak-ng") or shutil.which("espeak")
            if not espeak:
                logger.warning("Piper (%s) ou espeak não disponível; fala apenas em texto.", config.piper_bin)
                return
            subprocess.run(
                [espeak, "-v", "pt", "-w", out_wav, clean],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        logger.info("TTS sintetizado em %.3fs", time.perf_counter() - synthesis_started)
        if stop_event is not None and stop_event.is_set():
            return

        envelope = extract_wav_envelope(out_wav, fps=15.0) if on_level else []
        proc = subprocess.Popen(
            ["aplay", "-q", "-D", config.playback_device, out_wav],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        playback_started = time.perf_counter()
        try:
            if envelope and on_level is not None:
                for lvl in envelope:
                    if proc.poll() is not None:
                        break
                    if stop_event is not None and stop_event.is_set():
                        proc.terminate()
                        break
                    on_level(lvl)
                    time.sleep(1.0 / 15.0)
            while proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    proc.terminate()
                    break
                time.sleep(0.05)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            logger.info("Reprodução TTS terminou em %.3fs", time.perf_counter() - playback_started)
            if on_level is not None:
                on_level(0.0)
    finally:
        if os.path.exists(out_wav):
            os.remove(out_wav)


def handle_local_voice_command(text: str, ollama: OllamaClient) -> dict[str, Any] | None:
    """Deteta comandos de assistente pessoal e controlo antes de consultar o LLM."""
    return ollama.memory.try_handle_intent(text)


async def _send_json_safe(ws: Any, payload: dict[str, Any]) -> None:
    try:
        if not getattr(ws, "closed", False):
            await ws.send(json.dumps(payload, ensure_ascii=False))
    except (WebSocketClosed, OSError):
        pass


async def _send_state(
    ws: Any,
    estado: str,
    fala: str = "",
    *,
    piscar: bool = False,
    nivel: float | None = None,
    tema: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "type": "state",
        "estado": estado,
        "fala": fala,
        "origem": "voz",
    }
    if piscar:
        payload["piscar"] = True
    if nivel is not None:
        payload["nivel"] = round(max(0.0, min(1.0, nivel)), 3)
    if tema is not None:
        payload["tema"] = tema
    await ws.send(json.dumps(payload, ensure_ascii=False))


def _stream_llm_and_speak(
    ollama: OllamaClient,
    pergunta: str,
    voice_cfg: VoiceConfig,
    on_sentence_start: Callable[[str], None],
    on_level: Callable[[float], None],
    stop_event: threading.Event | None = None,
) -> str:
    """Executa streaming do Ollama e reproduz cada frase assim que fica pronta."""
    if not ollama.config.stream:
        llm_started = time.perf_counter()
        resposta = ollama.chat(pergunta)
        logger.info("LLM respondeu em %.3fs (modo não-stream)", time.perf_counter() - llm_started)
        if resposta:
            on_sentence_start(resposta)
            speak_text(resposta, voice_cfg, on_level=on_level, stop_event=stop_event)
        return resposta

    sentence_q: queue.Queue[str | None] = queue.Queue()
    spoken_parts: list[str] = []
    worker_errors: list[Exception] = []

    def _tts_worker() -> None:
        while True:
            item = sentence_q.get()
            try:
                if item is None:
                    return
                spoken_parts.append(item)
                on_sentence_start(" ".join(spoken_parts))
                try:
                    speak_text(item, voice_cfg, on_level=on_level, stop_event=stop_event)
                except Exception as exc:
                    worker_errors.append(exc)
                    logger.exception("Falha ao sintetizar ou reproduzir TTS")
            finally:
                sentence_q.task_done()

    worker = threading.Thread(target=_tts_worker, daemon=True)
    worker.start()

    buf = ""
    llm_started = time.perf_counter()
    first_delta_at: float | None = None
    try:
        for delta in ollama.chat_stream(pergunta, stop_event=stop_event):
            if stop_event is not None and stop_event.is_set():
                break
            if first_delta_at is None:
                first_delta_at = time.perf_counter()
            buf += delta
            ready, buf = split_complete_sentences(buf)
            for sentence in ready:
                clean = sanitize_for_speech(sentence)
                if clean:
                    sentence_q.put(clean)
        tail = sanitize_for_speech(buf)
        if tail:
            sentence_q.put(tail)
    finally:
        sentence_q.put(None)
        worker.join()

    first_delta_latency = (
        first_delta_at - llm_started if first_delta_at is not None else time.perf_counter() - llm_started
    )
    logger.info(
        "LLM: primeiro token em %.3fs; stream concluído em %.3fs",
        first_delta_latency,
        time.perf_counter() - llm_started,
    )
    if worker_errors:
        raise worker_errors[0]
    return " ".join(spoken_parts).strip()


async def _run_thread_with_stop(
    function: Callable[..., Any],
    *args: Any,
    cancel_event: threading.Event,
    **kwargs: Any,
) -> Any:
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        cancel_event.set()
        await asyncio.gather(task, return_exceptions=True)
        raise


async def run_voice_agent(config: AppConfig, ws_url: str | None = None) -> None:
    """Loop principal do agente de voz com reconexão automática e tolerância a falhas."""
    target_ws = ws_url or config.server.ws_url
    whisper_model = await asyncio.to_thread(load_whisper_model, config.voice)
    ollama = OllamaClient(config.llm)
    noise_floor = AdaptiveNoiseFloor(
        min_rms=config.voice.min_rms,
        multiplier=config.voice.noise_multiplier,
        enabled=config.voice.adaptive_vad,
    )

    loop = asyncio.get_running_loop()

    while True:
        try:
            async with connect_ws(target_ws) as ws:
                await _send_state(ws, "espera", "Pronto.", piscar=True)
                logger.info("Agente de voz ligado a %s", target_ws)

                while True:
                    await _send_state(ws, "ouvindo", "A ouvir...", nivel=0.1)

                    last_level_ts = 0.0

                    def _emit_mic_level(rms: float) -> None:
                        nonlocal last_level_ts
                        now = time.monotonic()
                        if now - last_level_ts < 0.12:
                            return
                        last_level_ts = now
                        norm = min(1.0, rms / max(1.0, noise_floor.threshold * 2.5))
                        asyncio.run_coroutine_threadsafe(
                            _send_json_safe(
                                ws, {"type": "audio", "nivel": round(norm, 3), "origem": "voz"}
                            ),
                            loop,
                        )

                    record_stop = threading.Event()
                    try:
                        wav_path = await _run_thread_with_stop(
                            record_speech_wav,
                            config.voice,
                            noise_floor,
                            _emit_mic_level,
                            drain_seconds=config.voice.audio_drain_seconds,
                            stop_event=record_stop,
                            cancel_event=record_stop,
                        )
                    except Exception as exc:
                        logger.error("Erro na gravação de áudio: %s", exc)
                        await _send_state(ws, "erro", "Microfone indisponível.")
                        await asyncio.sleep(3.0)
                        continue

                    if wav_path is None:
                        continue

                    capture_ended = time.perf_counter()
                    stt_started = time.perf_counter()
                    try:
                        texto = await asyncio.to_thread(
                            transcribe_wav,
                            whisper_model,
                            wav_path,
                            config.voice.whisper_language,
                            beam_size=config.voice.whisper_beam_size,
                            initial_prompt=ollama.memory.build_whisper_prompt(),
                            normalize_audio=config.voice.normalize_audio,
                        )
                    except Exception as exc:
                        logger.exception("Falha na transcrição STT")
                        await _send_state(ws, "erro", "Não consegui transcrever o áudio.")
                        await asyncio.sleep(1.0)
                        await _send_state(ws, "espera", "Pronto.", piscar=True)
                        continue
                    finally:
                        logger.info("STT concluído em %.3fs", time.perf_counter() - stt_started)
                    if not texto:
                        continue

                    texto = ollama.memory.apply_corrections(texto)
                    print(f"\nTu: {texto}")

                    local_cmd = handle_local_voice_command(texto, ollama)
                    if local_cmd is not None:
                        fala_cmd = local_cmd["fala"]
                        await _send_state(
                            ws,
                            local_cmd.get("estado", "feliz"),
                            fala_cmd,
                            tema=local_cmd.get("tema"),
                        )
                        speech_stop = threading.Event()
                        await _run_thread_with_stop(
                            speak_text,
                            fala_cmd,
                            config.voice,
                            cancel_event=speech_stop,
                            stop_event=speech_stop,
                        )
                        await _send_state(ws, "espera", fala_cmd, piscar=True)
                        await asyncio.sleep(config.voice.post_tts_cooldown)
                        continue

                    await _send_state(ws, "pensando", texto)

                    def _on_sentence(partial_text: str) -> None:
                        asyncio.run_coroutine_threadsafe(
                            _send_json_safe(
                                ws,
                                {
                                    "type": "state",
                                    "estado": "falando",
                                    "fala": partial_text,
                                    "origem": "voz",
                                },
                            ),
                            loop,
                        )

                    first_audio_logged = False

                    def _on_tts_level(lvl: float) -> None:
                        nonlocal first_audio_logged
                        if lvl > 0.0 and not first_audio_logged:
                            first_audio_logged = True
                            logger.info(
                                "Fim da captura até ao início do áudio: %.3fs",
                                time.perf_counter() - capture_ended,
                            )
                        asyncio.run_coroutine_threadsafe(
                            _send_json_safe(
                                ws, {"type": "audio", "nivel": lvl, "origem": "voz"}
                            ),
                            loop,
                        )

                    speech_stop = threading.Event()
                    try:
                        resposta = await _run_thread_with_stop(
                            _stream_llm_and_speak,
                            ollama,
                            texto,
                            config.voice,
                            _on_sentence,
                            _on_tts_level,
                            cancel_event=speech_stop,
                            stop_event=speech_stop,
                        )
                        if not resposta:
                            resposta = "Não obtive resposta neste momento."
                        print(f"Agente: {resposta}")
                        await _send_state(ws, "espera", resposta, piscar=True, nivel=0.0)
                    except requests.RequestException as exc:
                        logger.error("Erro ao contactar Ollama: %s", exc)
                        await _send_state(ws, "erro", "Ollama indisponível.")
                        await asyncio.sleep(2.5)
                        await _send_state(ws, "espera", "Pronto.", piscar=True)
                    except Exception as exc:
                        logger.error("Erro inesperado no turno de voz: %s", exc)
                        await _send_state(ws, "erro", "Erro interno no processamento.")
                        await asyncio.sleep(2.0)
                        await _send_state(ws, "espera", "Pronto.", piscar=True)

                    await asyncio.sleep(config.voice.post_tts_cooldown)

        except (OSError, ConnectionError, TimeoutError, WebSocketClosed) as exc:
            logger.warning("WebSocket indisponível (%s). A tentar em 2s...", exc)
            await asyncio.sleep(2.0)

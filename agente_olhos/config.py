"""Configuração centralizada para todos os módulos do Agente Olhos."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(slots=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8765
    ws_url: str = "ws://localhost:8765"
    heartbeat_interval: float = 20.0
    max_payload_bytes: int = 1_048_576


@dataclass(slots=True)
class VisionConfig:
    camera_name: str = "Logitech Webcam C930e"
    camera_index: int | None = None
    mode: str = "hybrid"  # "face", "motion", "hybrid"
    mirror: bool = True
    analysis_width: int = 320
    analysis_height: int = 240
    motion_threshold: int = 20
    motion_min_area: int = 300
    smoothing_alpha: float = 0.28
    use_one_euro: bool = True
    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.45
    deadband: float = 0.015
    send_interval: float = 0.04
    target_lost_timeout: float = 3.5
    face_hold_seconds: float = 0.7


@dataclass(slots=True)
class VoiceConfig:
    mic_device: str = "plughw:2,0"
    playback_device: str = "plughw:1,0"
    piper_bin: str = "/home/kamacupa/agente-env/bin/piper"
    piper_model: str = "/home/kamacupa/piper-voices/pt_BR-faber-medium.onnx"
    sample_rate: int = 16000
    whisper_model: str = "base"
    whisper_language: str = "pt"
    whisper_threads: int = 2
    whisper_compute_type: str = "int8"
    whisper_beam_size: int = 1
    normalize_audio: bool = True
    min_rms: float = 550.0
    adaptive_vad: bool = True
    noise_multiplier: float = 2.2
    preroll_seconds: float = 0.5
    silence_seconds: float = 0.65
    max_record_seconds: float = 14.0
    audio_drain_seconds: float = 0.25
    post_tts_cooldown: float = 0.45


@dataclass(slots=True)
class LLMConfig:
    ollama_url: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    memory_path: str = str(PROJECT_ROOT / "data" / "memoria.json")
    system_prompt: str = (
        "És o Olhos, o assistente pessoal inteligente do utilizador. "
        "Fala sempre em português claro, natural, direto e útil (no máximo 2 a 3 frases curtas). "
        "Usa o contexto pessoal, a hora atual e as tarefas do utilizador quando forem relevantes. "
        "Não uses listas com marcadores, markdown nem emojis porque as respostas são lidas em voz alta. "
        "Só guarda factos pessoais quando o utilizador pedir explicitamente para os guardar. "
        "Se a pergunta estiver ambígua ou incompleta, pede educadamente para esclarecer."
    )
    max_history_turns: int = 4
    num_ctx: int = 2048
    num_predict: int = 96
    keep_alive: str = "30m"
    temperature: float = 0.3
    top_p: float = 0.9
    repeat_penalty: float = 1.15
    timeout: float = 90.0
    stream: bool = True


@dataclass(slots=True)
class UIConfig:
    default_theme: str = "minion"  # "minion", "cyber", "oled"


@dataclass(slots=True)
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ui: UIConfig = field(default_factory=UIConfig)


def _coerce_value(current: Any, raw: Any) -> Any:
    if isinstance(current, bool):
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in {"1", "true", "sim", "yes", "on"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if current is None:
        if raw in ("", "none", "None", None):
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return str(raw)
    return str(raw)


def _apply_section(obj: Any, data: dict[str, Any]) -> None:
    valid_names = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key in valid_names:
            current = getattr(obj, key)
            setattr(obj, key, _coerce_value(current, value))


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Carrega configuração a partir de defaults, ficheiro TOML opcional e variáveis de ambiente."""
    cfg = AppConfig()

    candidate = config_path or os.environ.get("AGENTE_CONFIG")
    if candidate is None:
        default_toml = PROJECT_ROOT / "config.toml"
        if default_toml.is_file():
            candidate = default_toml

    if candidate is not None:
        path = Path(candidate)
        if path.is_file():
            with path.open("rb") as fh:
                parsed = tomllib.load(fh)
            for section_name, section_obj in (
                ("server", cfg.server),
                ("vision", cfg.vision),
                ("voice", cfg.voice),
                ("llm", cfg.llm),
                ("ui", cfg.ui),
            ):
                if isinstance(parsed.get(section_name), dict):
                    _apply_section(section_obj, parsed[section_name])

    env_map: list[tuple[str, Any, str]] = [
        ("AGENTE_HOST", cfg.server, "host"),
        ("AGENTE_PORT", cfg.server, "port"),
        ("AGENTE_WS_URL", cfg.server, "ws_url"),
        ("AGENTE_CAMERA_NAME", cfg.vision, "camera_name"),
        ("AGENTE_CAMERA_INDEX", cfg.vision, "camera_index"),
        ("AGENTE_VISION_MODE", cfg.vision, "mode"),
        ("AGENTE_MIRROR", cfg.vision, "mirror"),
        ("AGENTE_MIC_DEVICE", cfg.voice, "mic_device"),
        ("AGENTE_PLAYBACK_DEVICE", cfg.voice, "playback_device"),
        ("AGENTE_PIPER_BIN", cfg.voice, "piper_bin"),
        ("AGENTE_PIPER_MODEL", cfg.voice, "piper_model"),
        ("AGENTE_WHISPER_MODEL", cfg.voice, "whisper_model"),
        ("AGENTE_WHISPER_LANGUAGE", cfg.voice, "whisper_language"),
        ("AGENTE_WHISPER_THREADS", cfg.voice, "whisper_threads"),
        ("AGENTE_WHISPER_COMPUTE_TYPE", cfg.voice, "whisper_compute_type"),
        ("AGENTE_WHISPER_BEAM", cfg.voice, "whisper_beam_size"),
        ("AGENTE_NORMALIZE_AUDIO", cfg.voice, "normalize_audio"),
        ("AGENTE_LIMIAR_RMS", cfg.voice, "min_rms"),
        ("AGENTE_ADAPTIVE_VAD", cfg.voice, "adaptive_vad"),
        ("AGENTE_OLLAMA_URL", cfg.llm, "ollama_url"),
        ("AGENTE_OLLAMA_MODEL", cfg.llm, "model"),
        ("AGENTE_OLLAMA_KEEP_ALIVE", cfg.llm, "keep_alive"),
        ("AGENTE_MEMORY_PATH", cfg.llm, "memory_path"),
        ("AGENTE_OLLAMA_STREAM", cfg.llm, "stream"),
        ("AGENTE_UI_THEME", cfg.ui, "default_theme"),
    ]
    for env_key, target_obj, attr in env_map:
        if env_key in os.environ:
            current = getattr(target_obj, attr)
            setattr(target_obj, attr, _coerce_value(current, os.environ[env_key]))

    # Garante consistência do ws_url se apenas a porta foi alterada
    if "AGENTE_PORT" in os.environ and "AGENTE_WS_URL" not in os.environ:
        cfg.server.ws_url = f"ws://localhost:{cfg.server.port}"

    return cfg

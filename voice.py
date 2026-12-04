import asyncio
import json
import re
import subprocess
import tempfile
import tomllib
import wave
from pathlib import Path
import numpy as np
import requests
import websockets

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.toml"
MEMORY_PATH = BASE_DIR / "memoria_pessoal.json"


def load_config(config_path: Path | None = None) -> dict:
    target = Path(config_path) if config_path else CONFIG_PATH
    if target.exists():
        with open(target, "rb") as f:
            return tomllib.load(f)
    return {}


def load_memory() -> list[str]:
    if MEMORY_PATH.exists():
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return ["O utilizador chama-se Wilson e usa Raspberry Pi 5."]


def save_memory_fact(fact: str) -> None:
    facts = load_memory()
    fact_clean = fact.strip()
    if fact_clean and fact_clean not in facts:
        facts.append(fact_clean)
        with open(MEMORY_PATH, "w", encoding="utf-8") as f:
            json.dump(facts, f, ensure_ascii=False, indent=2)


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_`#>-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


async def send_state(ws_url: str, state: str) -> None:
    try:
        async with websockets.connect(ws_url, open_timeout=2, close_timeout=2) as ws:
            await ws.send(json.dumps({"type": "state", "state": state}))
    except Exception:
        pass


def record_audio_rms(mic_device: str, min_rms: float, silence_seconds: float, normalize: bool) -> Path | None:
    sample_rate = 16000
    chunk_seconds = 0.25
    chunk_samples = int(sample_rate * chunk_seconds)
    max_silence_chunks = max(1, int(silence_seconds / chunk_seconds))

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_path = Path(tmp.name)
    tmp.close()

    cmd = [
        "arecord",
        "-D", mic_device,
        "-f", "S16_LE",
        "-r", str(sample_rate),
        "-c", "1",
        "-t", "raw",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    recorded_chunks: list[np.ndarray] = []
    speaking = False
    silence_chunks = 0

    try:
        while True:
            raw = proc.stdout.read(chunk_samples * 2) if proc.stdout else b""
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0

            if rms >= min_rms:
                speaking = True
                silence_chunks = 0
                recorded_chunks.append(samples)
            elif speaking:
                recorded_chunks.append(samples)
                silence_chunks += 1
                if silence_chunks >= max_silence_chunks:
                    break
    finally:
        proc.terminate()
        proc.wait(timeout=2)

    if not speaking or not recorded_chunks:
        wav_path.unlink(missing_ok=True)
        return None

    audio = np.concatenate(recorded_chunks)
    if normalize:
        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            audio = (audio / peak) * 28000.0

    audio_int16 = np.clip(audio, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())

    return wav_path


def transcribe_audio(model, wav_path: Path, voice_cfg: dict) -> str:
    segments, _ = model.transcribe(
        str(wav_path),
        language=voice_cfg.get("whisper_language", "pt"),
        beam_size=int(voice_cfg.get("whisper_beam_size", 3)),
        vad_filter=True,
        initial_prompt="Assistente pessoal em português sobre Raspberry Pi, código e tarefas diárias.",
    )
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


def ask_ollama(user_text: str, history: list[dict], llm_cfg: dict) -> str:
    lower = user_text.lower().strip()
    for prefix in ("lembra-te que ", "lembra que ", "guarda que "):
        if lower.startswith(prefix):
            fact = user_text[len(prefix):].strip()
            save_memory_fact(fact)
            return f"Entendido, vou lembrar-me de que {fact}."

    facts_block = "\n".join(f"- {f}" for f in load_memory())
    system_prompt = (
        "És o assistente pessoal do Wilson. Responde em português de forma clara, "
        "curta e natural, sem markdown, asteriscos ou emojis, pois será lido em voz alta.\n"
        f"Memória persistente:\n{facts_block}"
    )

    max_turns = int(llm_cfg.get("max_history_turns", 10))
    messages = [{"role": "system", "content": system_prompt}] + history[-(max_turns * 2):]
    messages.append({"role": "user", "content": user_text})

    payload = {
        "model": llm_cfg.get("model", "llama3.2:3b"),
        "messages": messages,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "num_ctx": int(llm_cfg.get("num_ctx", 3072)),
            "num_predict": int(llm_cfg.get("num_predict", 160)),
            "temperature": float(llm_cfg.get("temperature", 0.3)),
        },
    }

    r = requests.post(
        f"{llm_cfg.get('ollama_url', 'http://localhost:11434')}/api/chat",
        json=payload,
        timeout=45,
    )
    r.raise_for_status()
    reply = clean_for_speech(r.json()["message"]["content"])

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply})
    return reply


def speak_text(text: str, voice_cfg: dict) -> None:
    if not text:
        return
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    out_wav = Path(tmp.name)
    tmp.close()

    try:
        piper_bin = voice_cfg.get("piper_bin", "piper")
        piper_model = voice_cfg["piper_model"]
        playback_device = voice_cfg.get("playback_device", "plughw:1,0")

        subprocess.run(
            [piper_bin, "--model", piper_model, "--output_file", str(out_wav)],
            input=text.encode("utf-8"),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["aplay", "-D", playback_device, str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        out_wav.unlink(missing_ok=True)


async def run_voice_agent(cfg: dict | None = None, ws_url: str | None = None) -> None:
    cfg = cfg or load_config()
    server_cfg = cfg.get("server", {})
    voice_cfg = cfg.get("voice", {})
    llm_cfg = cfg.get("llm", {})
    target_ws = ws_url or server_cfg.get("ws_url", "ws://localhost:8765")

    from faster_whisper import WhisperModel

    model_name = voice_cfg.get("whisper_model", "base")
    threads = int(voice_cfg.get("whisper_threads", 4))
    whisper_model = await asyncio.to_thread(
        lambda: WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    )

    history: list[dict] = []
    print(f"Assistente pronto (Whisper={model_name}, LLM={llm_cfg.get('model', 'llama3.2:3b')}).")

    while True:
        await send_state(target_ws, "ouvindo")
        wav_path = await asyncio.to_thread(
            record_audio_rms,
            voice_cfg.get("mic_device", "plughw:2,0"),
            float(voice_cfg.get("min_rms", 550.0)),
            float(voice_cfg.get("silence_seconds", 1.15)),
            bool(voice_cfg.get("normalize_audio", True)),
        )
        if wav_path is None:
            await send_state(target_ws, "espera")
            await asyncio.sleep(0.2)
            continue

        await send_state(target_ws, "pensando")
        try:
            user_text = await asyncio.to_thread(transcribe_audio, whisper_model, wav_path, voice_cfg)
        finally:
            wav_path.unlink(missing_ok=True)

        if not user_text:
            await send_state(target_ws, "espera")
            continue

        print(f"Tu: {user_text}")
        reply = await asyncio.to_thread(ask_ollama, user_text, history, llm_cfg)
        print(f"Assistente: {reply}")

        await send_state(target_ws, "falando")
        await asyncio.to_thread(speak_text, reply, voice_cfg)
        await send_state(target_ws, "espera")
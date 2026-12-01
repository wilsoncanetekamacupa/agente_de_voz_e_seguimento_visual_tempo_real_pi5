import asyncio
import json
import os
import re
import subprocess
import tempfile
import wave
import numpy as np
import requests
import websockets
from faster_whisper import WhisperModel

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("OMP_NUM_THREADS", "4")

WS_URL = "ws://localhost:8765"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO_OLLAMA = "llama3.2:3b"

MIC_DEVICE = "plughw:2,0"
ALSA_PLAYBACK = "plughw:1,0"
PIPER_BIN = "/home/kamacupa/agente-env/bin/piper"
PIPER_MODEL = "/home/kamacupa/piper-voices/pt_BR-faber-medium.onnx"

SAMPLE_RATE = 16000
WHISPER_MODEL = "tiny"
LIMIAR_RMS = 900.0
SILENCIO_SEGUNDOS = 1.0


def gravar_fala(
    max_segundos: float = 10.0,
    silencio_segundos: float = SILENCIO_SEGUNDOS,
    limiar_rms: float = LIMIAR_RMS,
) -> str | None:
    bloco_dur = 0.15
    bloco_samples = int(SAMPLE_RATE * bloco_dur)
    bytes_por_bloco = bloco_samples * 2

    cmd = [
        "arecord",
        "-q",
        "-D",
        MIC_DEVICE,
        "-f",
        "S16_LE",
        "-r",
        str(SAMPLE_RATE),
        "-c",
        "1",
        "-t",
        "raw",
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frames_raw = bytearray()
    falou = False
    silencio_acumulado = 0.0
    tempo_total = 0.0

    try:
        while tempo_total < max_segundos:
            chunk = proc.stdout.read(bytes_por_bloco)
            if not chunk or len(chunk) < bytes_por_bloco:
                break

            tempo_total += bloco_dur
            amostras = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(amostras ** 2))) if amostras.size else 0.0

            if rms >= limiar_rms:
                falou = True
                silencio_acumulado = 0.0
                frames_raw.extend(chunk)
            elif falou:
                silencio_acumulado += bloco_dur
                frames_raw.extend(chunk)
                if silencio_acumulado >= silencio_segundos:
                    break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    if not falou or len(frames_raw) < SAMPLE_RATE * 2 * 0.4:
        return None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(bytes(frames_raw))

    return wav_path


def transcrever_audio(model: WhisperModel, wav_path: str) -> str:
    try:
        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        segments, _ = model.transcribe(
            audio,
            language="pt",
            vad_filter=True,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
        )
        texto = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        if len(texto.split()) < 2:
            return ""
        return texto
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def limpar_para_fala(texto: str) -> str:
    texto = re.sub(r"[*_`#~<>]+", "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def responder_ollama(pergunta: str) -> str:
    prompt = (
        "Responde em português claro, simples e direto. "
        "Usa no máximo 2 frases curtas. "
        "Não inventes informações, não uses listas, não uses emojis e não faças perguntas desnecessárias. "
        "Se a pergunta não fizer sentido ou estiver confusa, diz apenas que não percebeste bem e pede para repetir.\n\n"
        f"Pergunta: {pergunta}\n"
        "Resposta clara:"
    )
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": MODELO_OLLAMA,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "num_predict": 65,
                "temperature": 0.25,
                "top_p": 0.85,
                "repeat_penalty": 1.15,
                "num_ctx": 512,
            },
        },
        timeout=120,
    )
    resp.raise_for_status()
    bruto = resp.json().get("response", "").strip()
    return limpar_para_fala(bruto)


def falar_piper(texto: str) -> None:
    texto = limpar_para_fala(texto)
    if not texto:
        return

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_wav = tmp.name

    try:
        subprocess.run(
            [PIPER_BIN, "--model", PIPER_MODEL, "--output_file", out_wav],
            input=texto.encode("utf-8"),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["aplay", "-q", "-D", ALSA_PLAYBACK, out_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        if os.path.exists(out_wav):
            os.remove(out_wav)


async def enviar_estado(ws, estado: str, fala: str = "", piscar: bool = False):
    payload = {"estado": estado, "fala": fala}
    if piscar:
        payload["piscar"] = True
    await ws.send(json.dumps(payload))


async def main():
    whisper_model = WhisperModel(
        WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=4
    )

    while True:
        try:
            async with websockets.connect(
                WS_URL, ping_interval=60, ping_timeout=120
            ) as ws:
                await enviar_estado(ws, "espera", "Pronto.", piscar=True)

                while True:
                    await enviar_estado(ws, "ouvindo", "A ouvir...")
                    wav_path = await asyncio.to_thread(gravar_fala)
                    if wav_path is None:
                        continue

                    texto = await asyncio.to_thread(
                        transcrever_audio, whisper_model, wav_path
                    )
                    if not texto:
                        continue

                    print(f"\nTu: {texto}")
                    await enviar_estado(ws, "pensando", texto)

                    resposta = await asyncio.to_thread(responder_ollama, texto)
                    print(f"Agente: {resposta}")

                    await enviar_estado(ws, "falando", resposta)
                    await asyncio.to_thread(falar_piper, resposta)

                    await enviar_estado(ws, "espera", resposta, piscar=True)

        except (OSError, websockets.exceptions.WebSocketException):
            await asyncio.sleep(2)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nEncerrado.")

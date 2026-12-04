"""Entrypoint do agente de voz (Microfone ALSA -> Whisper -> Ollama -> Piper)."""

from __future__ import annotations

import argparse
import asyncio
import logging

from agente_olhos.config import load_config
from agente_olhos.voice import run_voice_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Agente de voz completo para o Agente Olhos")
    parser.add_argument("--ws-url", help="URL WebSocket do servidor (ex: ws://localhost:8765)")
    parser.add_argument("--model", help="Modelo Ollama (ex: llama3.2:3b)")
    parser.add_argument("--mic", help="Dispositivo de entrada ALSA (ex: plughw:2,0)")
    parser.add_argument("--playback", help="Dispositivo de saída ALSA (ex: plughw:1,0)")
    parser.add_argument("--no-stream", action="store_true", help="Desativar streaming de resposta")
    parser.add_argument("--config", help="Caminho para ficheiro config.toml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    if args.model:
        cfg.llm.model = args.model
    if args.mic:
        cfg.voice.mic_device = args.mic
    if args.playback:
        cfg.voice.playback_device = args.playback
    if args.no_stream:
        cfg.llm.stream = False

    try:
        asyncio.run(run_voice_agent(cfg, ws_url=args.ws_url))
    except KeyboardInterrupt:
        print("\nAgente de voz encerrado.")


if __name__ == "__main__":
    main()

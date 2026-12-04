"""Rastreador visual para câmara USB (ex: Logitech C930e no Raspberry Pi 5)."""

from __future__ import annotations

import argparse
import asyncio
import logging

from agente_olhos.config import load_config
from agente_olhos.vision import run_tracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Rastreador visual USB para o Agente Olhos")
    parser.add_argument("--ws-url", help="URL WebSocket do servidor (ex: ws://localhost:8765)")
    parser.add_argument("--mode", choices=["hybrid", "face", "motion"], help="Modo de deteção")
    parser.add_argument("--camera-index", type=int, help="Índice explícito /dev/videoN")
    parser.add_argument("--preview", action="store_true", help="Mostrar janela de diagnóstico")
    parser.add_argument("--config", help="Caminho para ficheiro config.toml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    ws_url = args.ws_url or cfg.server.ws_url
    if args.mode:
        cfg.vision.mode = args.mode
    if args.camera_index is not None:
        cfg.vision.camera_index = args.camera_index

    try:
        asyncio.run(run_tracker(cfg.vision, ws_url, source_name="usb", preview=args.preview))
    except KeyboardInterrupt:
        print("\nRastreador USB encerrado.")


if __name__ == "__main__":
    main()

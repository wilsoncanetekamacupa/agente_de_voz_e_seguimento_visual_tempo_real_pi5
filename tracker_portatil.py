"""Rastreador visual para portátil (com janela opcional e reconexão automática)."""

from __future__ import annotations

import argparse
import asyncio
import logging

from agente_olhos.config import load_config
from agente_olhos.vision import run_tracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Rastreador visual do portátil para o Agente Olhos")
    parser.add_argument(
        "--ws-url",
        help="URL WebSocket do servidor (ex: ws://192.168.100.58:8765)",
    )
    parser.add_argument("--mode", choices=["face", "hybrid", "motion"], default="face")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="Executar sem janela de preview")
    parser.add_argument("--config", help="Caminho para ficheiro config.toml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    ws_url = args.ws_url or cfg.server.ws_url
    cfg.vision.mode = args.mode
    cfg.vision.camera_index = args.camera_index

    try:
        asyncio.run(
            run_tracker(
                cfg.vision,
                ws_url,
                source_name="portatil",
                preview=not args.headless,
            )
        )
    except KeyboardInterrupt:
        print("\nRastreador portátil encerrado.")


if __name__ == "__main__":
    main()

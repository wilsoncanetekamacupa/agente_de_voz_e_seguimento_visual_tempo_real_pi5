"""Entrypoint do servidor HTTP + WebSocket do Agente Olhos."""

from __future__ import annotations

import argparse
import asyncio
import logging

from agente_olhos.config import load_config
from agente_olhos.hub import serve_forever


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor HTTP + WebSocket do Agente Olhos")
    parser.add_argument("--host", help="Endereço de escuta (ex: 0.0.0.0)")
    parser.add_argument("--port", type=int, help="Porta TCP (ex: 8765)")
    parser.add_argument("--config", help="Caminho para ficheiro config.toml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port

    try:
        asyncio.run(serve_forever(cfg))
    except KeyboardInterrupt:
        print("\nServidor encerrado.")


if __name__ == "__main__":
    main()

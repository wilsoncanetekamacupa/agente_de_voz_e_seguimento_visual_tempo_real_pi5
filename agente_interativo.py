"""Modo interativo rápido: inicia o servidor e abre a interface visual no tema Cyber."""

from __future__ import annotations

import asyncio
import threading
import webbrowser

from agente_olhos.config import load_config
from agente_olhos.hub import EyesHub


async def _run_interactive() -> None:
    cfg = load_config()
    cfg.ui.default_theme = "cyber"
    hub = EyesHub(config=cfg)
    await hub.start()

    url = f"http://localhost:{hub.port}"
    print(f"Interface interativa disponível em {url}")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        await asyncio.Future()
    finally:
        await hub.stop()


if __name__ == "__main__":
    try:
        asyncio.run(_run_interactive())
    except KeyboardInterrupt:
        print("\nModo interativo encerrado.")

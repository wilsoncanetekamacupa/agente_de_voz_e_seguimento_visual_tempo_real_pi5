"""Launcher unificado para iniciar Servidor, Interface, Rastreador e Agente de Voz."""

from __future__ import annotations

import argparse
import asyncio
import logging
import threading
import webbrowser

from agente_olhos.config import load_config
from agente_olhos.hub import EyesHub
from agente_olhos.vision import run_tracker
from agente_olhos.voice import run_voice_agent


async def _run_all(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port
        cfg.server.ws_url = f"ws://localhost:{args.port}"
    if args.theme:
        cfg.ui.default_theme = args.theme
    if args.mode:
        cfg.vision.mode = args.mode

    hub = EyesHub(config=cfg)
    await hub.start()

    ws_local = f"ws://localhost:{hub.port}"
    http_local = f"http://localhost:{hub.port}"
    print(f"Agente Olhos ativo em {http_local}")

    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(http_local)).start()

    tasks: list[asyncio.Task[None]] = []
    if args.vision:
        tasks.append(
            asyncio.create_task(
                run_tracker(
                    cfg.vision,
                    ws_local,
                    source_name="usb",
                    preview=args.preview,
                )
            )
        )
    if args.voice:
        tasks.append(asyncio.create_task(run_voice_agent(cfg, ws_url=ws_local)))

    try:
        if tasks:
            await asyncio.gather(*tasks)
        else:
            await asyncio.Future()
    finally:
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await hub.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launcher unificado do Agente Olhos")
    parser.add_argument("--host", help="Endereço de escuta do servidor")
    parser.add_argument("--port", type=int, help="Porta HTTP + WebSocket (padrão: 8765)")
    parser.add_argument("--theme", choices=["minion", "cyber", "oled"], help="Tema inicial")
    parser.add_argument("--vision", action="store_true", help="Ativar rastreador visual USB")
    parser.add_argument("--mode", choices=["hybrid", "face", "motion"], help="Modo de visão")
    parser.add_argument("--preview", action="store_true", help="Mostrar janela de preview da câmara")
    parser.add_argument("--voice", action="store_true", help="Ativar agente de voz")
    parser.add_argument("--open", action="store_true", help="Abrir interface no navegador")
    parser.add_argument("--config", help="Caminho para ficheiro config.toml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        asyncio.run(_run_all(args))
    except KeyboardInterrupt:
        print("\nAgente Olhos encerrado.")


if __name__ == "__main__":
    main()

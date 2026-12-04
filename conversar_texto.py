"""Cliente de conversação por texto com memória, comandos e sincronização visual."""

from __future__ import annotations

import argparse
import asyncio
import json

import requests

from agente_olhos.config import load_config
from agente_olhos.llm import OllamaClient
from agente_olhos.ws_transport import WebSocketClosed, connect_ws


async def run_text_chat(ws_url: str, config_path: str | None = None, model: str | None = None) -> None:
    cfg = load_config(config_path)
    if model:
        cfg.llm.model = model
    ollama = OllamaClient(cfg.llm)

    while True:
        try:
            async with connect_ws(ws_url) as ws:
                print(
                    f"Ligado aos olhos em {ws_url}! "
                    "Escreve uma pergunta (/limpar, /tema minion|cyber|oled, ou 'sair')."
                )
                await ws.send(
                    json.dumps(
                        {
                            "type": "state",
                            "estado": "espera",
                            "fala": "Pronto! Faz uma pergunta.",
                            "piscar": True,
                            "origem": "texto",
                        }
                    )
                )

                while True:
                    pergunta = (await asyncio.to_thread(input, "\nTu: ")).strip()
                    if not pergunta:
                        continue
                    if pergunta.lower() in ("sair", "exit", "quit", "/sair"):
                        return
                    if pergunta.lower() in ("/limpar", "/clear"):
                        ollama.clear_history()
                        print("Histórico de conversa limpo.")
                        continue
                    if pergunta.lower().startswith("/tema "):
                        tema = pergunta.split(None, 1)[1].strip().lower()
                        await ws.send(json.dumps({"type": "theme", "tema": tema, "origem": "texto"}))
                        print(f"Tema enviado: {tema}")
                        continue

                    ollama.memory.load()
                    pergunta = ollama.memory.apply_corrections(pergunta)
                    local_cmd = ollama.memory.try_handle_intent(pergunta)
                    if local_cmd is not None:
                        resposta = local_cmd["fala"]
                        print(f"Agente: {resposta}")
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "state",
                                    "estado": local_cmd.get("estado", "feliz"),
                                    "fala": resposta,
                                    "tema": local_cmd.get("tema"),
                                    "origem": "texto",
                                }
                            )
                        )
                        continue

                    await ws.send(
                        json.dumps(
                            {
                                "type": "state",
                                "estado": "pensando",
                                "fala": pergunta,
                                "origem": "texto",
                            }
                        )
                    )

                    try:
                        resposta = await asyncio.to_thread(ollama.chat, pergunta)
                        if not resposta:
                            resposta = "Não obtive resposta."
                        print(f"Agente: {resposta}")

                        await ws.send(
                            json.dumps(
                                {
                                    "type": "state",
                                    "estado": "falando",
                                    "fala": resposta,
                                    "origem": "texto",
                                }
                            )
                        )
                        await asyncio.sleep(min(5.0, max(1.5, len(resposta) * 0.045)))

                        await ws.send(
                            json.dumps(
                                {
                                    "type": "state",
                                    "estado": "espera",
                                    "fala": resposta,
                                    "piscar": True,
                                    "origem": "texto",
                                }
                            )
                        )
                    except requests.RequestException as exc:
                        print(f"Erro Ollama: {exc}")
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "state",
                                    "estado": "erro",
                                    "fala": "Ollama indisponível.",
                                    "origem": "texto",
                                }
                            )
                        )
        except (OSError, ConnectionError, TimeoutError, WebSocketClosed) as exc:
            print(f"WebSocket indisponível ({exc}). A tentar novamente em 2s...")
            await asyncio.sleep(2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Conversa em texto sincronizada com o Agente Olhos")
    parser.add_argument("--ws-url", help="URL WebSocket do servidor")
    parser.add_argument("--model", help="Modelo Ollama")
    parser.add_argument("--config", help="Caminho para ficheiro config.toml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ws_url = args.ws_url or cfg.server.ws_url

    try:
        asyncio.run(run_text_chat(ws_url, config_path=args.config, model=args.model))
    except KeyboardInterrupt:
        print("\nConversa encerrada.")


if __name__ == "__main__":
    main()

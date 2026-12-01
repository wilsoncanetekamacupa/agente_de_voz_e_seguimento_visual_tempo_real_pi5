import asyncio
import json
import requests
import websockets

WS_URL = "ws://localhost:8765"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODELO = "llama3.2:3b"


def consultar_ollama(pergunta: str) -> str:
    prompt = (
        "És um assistente interativo simpático e direto. "
        "Responde em português em no máximo 2 ou 3 frases curtas.\n\n"
        f"Pergunta: {pergunta}"
    )
    resp = requests.post(
        OLLAMA_URL,
        json={"model": MODELO, "prompt": prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


async def main():
    async with websockets.connect(WS_URL, ping_interval=30, ping_timeout=60) as ws:
        print("Ligado aos olhos em ws://localhost:8765! Escreve uma pergunta (ou 'sair').")
        await ws.send(
            json.dumps({"estado": "espera", "fala": "Pronto! Faz uma pergunta.", "piscar": True})
        )

        while True:
            pergunta = await asyncio.to_thread(input, "\nTu: ")
            pergunta = pergunta.strip()
            if not pergunta:
                continue
            if pergunta.lower() in ("sair", "exit", "quit"):
                break

            await ws.send(
                json.dumps({"estado": "pensando", "fala": f"A pensar sobre: {pergunta}"})
            )

            resposta = await asyncio.to_thread(consultar_ollama, pergunta)
            print(f"Agente: {resposta}")

            await ws.send(json.dumps({"estado": "falando", "fala": resposta}))
            await asyncio.sleep(3)

            await ws.send(
                json.dumps({"estado": "espera", "fala": resposta, "piscar": True})
            )


if __name__ == "__main__":
    asyncio.run(main())

import asyncio
import json
import websockets

CLIENTES = set()

async def handler(websocket):
    CLIENTES.add(websocket)
    print(f"Cliente ligado. Total: {len(CLIENTES)}")
    try:
        async for mensagem in websocket:
            # Valida JSON antes de retransmitir para os navegadores/olhos
            try:
                dados = json.loads(mensagem)
            except json.JSONDecodeError:
                continue

            payload = json.dumps(dados)
            if CLIENTES:
                await asyncio.gather(
                    *(c.send(payload) for c in list(CLIENTES)),
                    return_exceptions=True,
                )
    finally:
        CLIENTES.discard(websocket)
        print(f"Cliente desligado. Total: {len(CLIENTES)}")

async def main():
    async with websockets.serve(handler, "0.0.0.0", 8765):
        print("Servidor WebSocket ativo em ws://0.0.0.0:8765")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())

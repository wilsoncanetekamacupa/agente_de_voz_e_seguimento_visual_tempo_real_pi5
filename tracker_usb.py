import asyncio
import json
import time
import cv2
import websockets

WS_URL = "ws://localhost:8765"
INDICE_CAMARA = 8
ALPHA = 0.25
INVERTER_X = False
INTERVALO_ENVIO = 0.04
LIMIAR_PIXEIS = 25
AREA_MINIMA = 400


def abrir_camara(indice: int):
    cap = cv2.VideoCapture(indice, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def detectar_movimento(cap, anterior_gray):
    ret, frame = cap.read()
    if not ret or frame is None:
        return None, anterior_gray

    frame = cv2.flip(frame, 1)
    pequeno = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (15, 15), 0)

    if anterior_gray is None:
        return None, gray

    delta = cv2.absdiff(anterior_gray, gray)
    _, thresh = cv2.threshold(delta, LIMIAR_PIXEIS, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None, gray

    maior = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(maior) < AREA_MINIMA:
        return None, gray

    x, y, w, h = cv2.boundingRect(maior)
    h_img, w_img = gray.shape
    cx = (x + w * 0.5) / w_img
    cy = (y + h * 0.5) / h_img

    x_norm = (cx * 2.0) - 1.0
    y_norm = (cy * 2.0) - 1.0
    if INVERTER_X:
        x_norm = -x_norm

    return (max(-1.0, min(1.0, x_norm)), max(-1.0, min(1.0, y_norm))), gray


async def main():
    cap = abrir_camara(INDICE_CAMARA)
    if cap is None:
        print(f"Não foi possível abrir a câmara no índice {INDICE_CAMARA}.")
        return

    anterior_gray = None
    x_suave, y_suave = 0.0, 0.0
    ultimo_envio = 0.0
    print(f"Deteção de movimento ativa na câmara {INDICE_CAMARA} -> {WS_URL}")

    try:
        while True:
            try:
                async with websockets.connect(
                    WS_URL, ping_interval=60, ping_timeout=120
                ) as ws:
                    while True:
                        t0 = time.monotonic()
                        coords, anterior_gray = await asyncio.to_thread(
                            detectar_movimento, cap, anterior_gray
                        )

                        if coords is not None:
                            x_alvo, y_alvo = coords
                            x_suave += ALPHA * (x_alvo - x_suave)
                            y_suave += ALPHA * (y_alvo - y_suave)

                            if (t0 - ultimo_envio) >= INTERVALO_ENVIO:
                                ultimo_envio = t0
                                await ws.send(
                                    json.dumps({
                                        "x": round(x_suave, 3),
                                        "y": round(y_suave, 3),
                                    })
                                )

                        decorrido = time.monotonic() - t0
                        await asyncio.sleep(max(0.01, INTERVALO_ENVIO - decorrido))
            except (OSError, websockets.exceptions.WebSocketException) as exc:
                print(f"WebSocket desligado ({exc}). A tentar religar em 2s...")
                await asyncio.sleep(2)
    finally:
        cap.release()
        print("Câmara libertada.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nDeteção de movimento encerrada.")

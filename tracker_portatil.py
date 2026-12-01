import asyncio
import json
import cv2
import websockets

WS_URL = "ws://192.168.100.58:8765"

async def enviar_coordenadas():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Não foi possível abrir a câmara do portátil.")
        return

    x_suave, y_suave = 0.0, 0.0
    alpha = 0.35  # suavização do movimento (0.1 = mais suave, 0.8 = mais rápido)

    try:
        async with websockets.connect(WS_URL) as ws:
            print(f"Ligado aos olhos em {WS_URL}. Pressiona 'q' na janela da câmara para sair.")
            while True:
                ret, frame = cap.read()
                if not ret:
                    await asyncio.sleep(0.02)
                    continue

                # Espelha horizontalmente para parecer um espelho natural
                frame = cv2.flip(frame, 1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rostos = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
                )

                if len(rostos) > 0:
                    # Escolhe o maior rosto detetado
                    x, y, w, h = max(rostos, key=lambda r: r[2] * r[3])
                    centro_x = x + w / 2.0
                    centro_y = y + h / 2.0
                    h_img, w_img = gray.shape

                    # Normaliza para [-1, 1]
                    x_alvo = ((centro_x / w_img) * 2.0) - 1.0
                    y_alvo = ((centro_y / h_img) * 2.0) - 1.0

                    x_suave = x_suave + alpha * (x_alvo - x_suave)
                    y_suave = y_suave + alpha * (y_alvo - y_suave)

                    await ws.send(json.dumps({
                        "x": round(max(-1.0, min(1.0, x_suave)), 3),
                        "y": round(max(-1.0, min(1.0, y_suave)), 3)
                    }))

                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)

                cv2.imshow("Camera HP - Rastreamento", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                await asyncio.sleep(0.03)
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    asyncio.run(enviar_coordenadas())

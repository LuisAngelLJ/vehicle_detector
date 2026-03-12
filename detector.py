import cv2
import time
from ultralytics import YOLO

url = "https://streamgobuno.claro360.com/videoplay/CamPue1021510/index.m3u8"

model = YOLO("yolov8n.pt")

# clases de vehículos en COCO
vehicle_classes = [2, 3, 5, 7]

translation = {
    "car": "automóvil",
    "truck": "camión",
    "bus": "autobús",
    "motorcycle": "motocicleta"
}

cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("No se pudo abrir el stream")
    exit()

print("✅ Stream iniciado")

last_detection = 0
interval = 3

while True:

    ret, frame = cap.read()

    if not ret:
        print("El stream terminó o no hay más frames")
        break

    now = time.time()

    if now - last_detection >= interval:

        # YOLO solo detecta vehículos
        results = model(frame, classes=vehicle_classes)

        for result in results:
            for box in result.boxes:

                cls = int(box.cls[0])
                label = model.names[cls]

                if label in translation:
                    print("Vehiculo detectado:", translation[label])

        last_detection = now

cap.release()
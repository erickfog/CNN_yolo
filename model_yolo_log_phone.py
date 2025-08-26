# ============================================
# Detecção em tempo real com YOLOv8 + Webcam
# Salvando logs quando detectar "cell phone"
# ============================================

from ultralytics import YOLO
import cv2
import datetime

# Carregar modelo pré-treinado (leve para rodar em tempo real)
model = YOLO("yolov8n.pt")

# Abrir webcam
cap = cv2.VideoCapture(0)  # 0 = webcam padrão

# Arquivo de log
log_file = "detections.log"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Fazer inferência na imagem capturada
    results = model(frame, conf=0.5)

    # Iterar sobre as detecções
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])  # id da classe detectada
            label = r.names[cls_id]   # nome da classe

            if label == "cell phone":
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_text = f"[{timestamp}] Celular detectado\n"

                with open(log_file, "a") as f:
                    f.write(log_text)

                print(log_text.strip())

    # Renderizar predições diretamente no frame
    annotated_frame = results[0].plot()

    # Mostrar resultado
    cv2.imshow("YOLOv8 - Webcam", annotated_frame)

    # Tecla 'q' para sair
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Liberar recursos
cap.release()
cv2.destroyAllWindows()
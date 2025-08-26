# ============================================
# Detecção em tempo real com YOLOv8 + Webcam
# ============================================

from ultralytics import YOLO
import cv2

# Carregar modelo pré-treinado (leve para rodar em tempo real)
model = YOLO("yolov8n.pt")

# Abrir webcam
cap = cv2.VideoCapture(0)  # 0 = webcam padrão

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Fazer inferência na imagem capturada
    results = model(frame, conf=0.5)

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
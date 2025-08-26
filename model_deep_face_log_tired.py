from deepface import DeepFace
import cv2
import datetime

cap = cv2.VideoCapture(0)

# Arquivo de log
log_file = "fatigue_detections.log"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        results = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False)
        emotion = results[0]['dominant_emotion']  # acessar primeiro item da lista

        # Mostrar emoção na tela
        cv2.putText(frame, emotion, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Se detectar cansaço, salvar log
        if emotion.lower() in ["tired", "fatigue", "cansaço"]:  # ajustar conforme labels do modelo
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_text = f"[{timestamp}] Cansaço detectado\n"

            with open(log_file, "a") as f:
                f.write(log_text)

            print(log_text.strip())

    except Exception as e:
        print("Erro:", e)

    cv2.imshow("Detecção de Emoções", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
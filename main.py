import cv2
import mediapipe as mp
from deepface import DeepFace

mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.7
)

cap = cv2.VideoCapture(0)

frame_count = 0
last_result = None

print("📷 Camera started. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections:
        for detection in results.detections:
            box = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape

            x1 = int(box.xmin * w)
            y1 = int(box.ymin * h)
            x2 = int((box.xmin + box.width) * w)
            y2 = int((box.xmin + box.height) * h)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # 🔹 Resize for better accuracy
            face = cv2.resize(face, (224, 224))

            # 🔹 Analyze only every 10 frames
            if frame_count % 10 == 0:
                try:
                    last_result = DeepFace.analyze(
                        face,
                        actions=["age", "gender", "emotion"],
                        enforce_detection=True
                    )
                except Exception as e:
                    print("⚠️ DeepFace error:", e)

            if last_result:
                age = last_result[0]["age"]
                gender = last_result[0]["dominant_gender"]
                emotion = last_result[0]["dominant_emotion"]

                label = f"{gender}, {age}, {emotion}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    cv2.imshow("Face | Age | Gender | Emotion", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

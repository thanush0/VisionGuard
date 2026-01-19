import cv2
import os
from ultralytics import YOLO
from datetime import datetime

# ==== CONFIG ====
YOLO_MODEL_PATH = "C:/Projectx/face/yolo11n.pt"
DATASET_PATH = "C:/Projectx/face/dataset"
PERSON_NAME = input("Enter person name: ").strip().replace(" ", "_")
PERSON_PATH = os.path.join(DATASET_PATH, PERSON_NAME)
os.makedirs(PERSON_PATH, exist_ok=True)

SAVE_LIMIT = 100
IMAGE_SIZE = 160  # for FaceNet compatibility

# ==== Load YOLOv11 model ====
model = YOLO(YOLO_MODEL_PATH)

# ==== Start Webcam ====
cap = cv2.VideoCapture(0)
saved = 0
print(f"[INFO] Capturing face data for '{PERSON_NAME}'...")

while cap.isOpened() and saved < SAVE_LIMIT:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face = frame[y1:y2, x1:x2]
        if face.shape[0] < 40 or face.shape[1] < 40:
            continue

        # Resize face image
        face_resized = cv2.resize(face, (IMAGE_SIZE, IMAGE_SIZE))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")
        save_path = os.path.join(PERSON_PATH, f"{PERSON_NAME}_{timestamp}.jpg")
        cv2.imwrite(save_path, face_resized)
        saved += 1

        # Draw Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Saved: {saved}/{SAVE_LIMIT}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Face Capture (Press Q to exit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print(f"[DONE] Collected {saved} face images at: {PERSON_PATH}")

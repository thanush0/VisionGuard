import cv2
import torch
import joblib
import numpy as np
from PIL import Image
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from ultralytics import YOLO
import mediapipe as mp

# === Load Models ===
yolo = YOLO("C:/Projectx/face/yolo11n.pt")
facenet = InceptionResnetV1(pretrained='vggface2').eval()
clf = joblib.load("C:/Projectx/face/models/face_classifier.pkl")
le = joblib.load("C:/Projectx/face/models/label_encoder.pkl")

# === Face Embedding Prep ===
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def get_face_embedding(face_img):
    face_tensor = transform(face_img).unsqueeze(0)
    with torch.no_grad():
        emb = facenet(face_tensor)
    return emb.squeeze().numpy()

# === Pose Setup ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

# === Motion Prediction (Simple Rule Based) ===
def predict_action(landmarks):
    left_hand = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
    right_hand = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]

    # Simple rule-based logic
    if left_hand.y < nose.y and right_hand.y < nose.y:
        return "Waving"
    elif abs(left_hand.y - right_hand.y) < 0.1:
        return "Standing"
    else:
        return "Unknown"

# === Start Webcam ===
cap = cv2.VideoCapture(0)
print("[INFO] Starting camera...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # === Face Detection ===
    results = yolo(frame, verbose=False)[0]
    person_name = "Unknown"

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face = frame[y1:y2, x1:x2]
        if face.shape[0] < 40 or face.shape[1] < 40:
            continue

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        pil_face = Image.fromarray(face_rgb)
        emb = get_face_embedding(pil_face)
        pred = clf.predict([emb])[0]
        prob = clf.predict_proba([emb])[0].max()
        person_name = le.inverse_transform([pred])[0]
        break  # assume one person only for now

    # === Pose Detection ===
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(frame_rgb)
    action = "No Body Detected"

    if result.pose_landmarks:
        mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        landmarks = result.pose_landmarks.landmark
        action = predict_action(landmarks)

    # === Display Info ===
    label = f"{person_name} is {action}"
    cv2.putText(frame, label, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Live Face + Pose + Action", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

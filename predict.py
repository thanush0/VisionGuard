import cv2
import joblib
import torch
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from PIL import Image

# ==== CONFIG ====
YOLO_MODEL_PATH = "C:/Projectx/face/yolo11n.pt"
MODEL_PATH = "C:/Projectx/face/models/face_classifier.pkl"
ENCODER_PATH = "C:/Projectx/face/models/label_encoder.pkl"

# ==== Load Models ====
print("[INFO] Loading models...")
yolo = YOLO(YOLO_MODEL_PATH)
facenet = InceptionResnetV1(pretrained='vggface2').eval()
clf = joblib.load(MODEL_PATH)
le = joblib.load(ENCODER_PATH)

# ==== Preprocess ====
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def get_embedding(img):
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        emb = facenet(img)
    return emb.squeeze().numpy()

# ==== Start Camera ====
cap = cv2.VideoCapture(0)
print("[INFO] Starting camera...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame, verbose=False)[0]
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face = frame[y1:y2, x1:x2]
        if face.shape[0] < 40 or face.shape[1] < 40:
            continue

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        pil_face = Image.fromarray(face_rgb)
        embedding = get_embedding(pil_face)

        # Prediction
        pred = clf.predict([embedding])[0]
        prob = clf.predict_proba([embedding])[0].max()
        name = le.inverse_transform([pred])[0]

        # Draw box and label
        label = f"{name} ({prob*100:.1f}%)"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)

    cv2.imshow("Real-Time Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Camera stopped.")

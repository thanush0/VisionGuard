import os
import cv2
import joblib
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

# ==== CONFIG ====
DATASET_DIR = "C:/Projectx/face/dataset"
YOLO_MODEL_PATH = "C:/Projectx/face/yolo11n.pt"
MODEL_SAVE_PATH = "C:/Projectx/face/models/face_classifier.pkl"
LABEL_ENCODER_PATH = "C:/Projectx/face/models/label_encoder.pkl"

# ==== Load Models ====
print("[INFO] Loading YOLOv11 and FaceNet...")
yolo = YOLO(YOLO_MODEL_PATH)
facenet = InceptionResnetV1(pretrained='vggface2').eval()

# ==== Preprocess ====
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def extract_face(img):
    result = yolo(img, verbose=False)[0]
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face = img[y1:y2, x1:x2]
        if face.shape[0] < 40 or face.shape[1] < 40:
            continue
        return face
    return None

def get_embedding(img):
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        embedding = facenet(img)
    return embedding.squeeze().numpy()

# ==== Load Images and Train ====
X = []
y = []

print("[INFO] Preparing dataset...")
for person in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_path):
        continue
    for img_file in tqdm(os.listdir(person_path), desc=person):
        img_path = os.path.join(person_path, img_file)
        image = cv2.imread(img_path)
        face = extract_face(image)
        if face is None:
            continue
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        pil_face = Image.fromarray(face_rgb)
        embedding = get_embedding(pil_face)
        X.append(embedding)
        y.append(person)

# ==== Encode Labels and Train Classifier ====
print("[INFO] Training classifier...")
le = LabelEncoder()
y_enc = le.fit_transform(y)

clf = SVC(kernel='linear', probability=True)
clf.fit(X, y_enc)

# ==== Save Model ====
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
joblib.dump(clf, MODEL_SAVE_PATH)
joblib.dump(le, LABEL_ENCODER_PATH)

print(f"[DONE] Model saved to {MODEL_SAVE_PATH}")
print(f"[DONE] Labels saved to {LABEL_ENCODER_PATH}")

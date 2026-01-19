import os
import cv2
import seaborn as sns
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
import torch

# ==== CONFIG ====
DATASET_DIR = "C:/Projectx/face/dataset"
YOLO_MODEL_PATH = "C:/Projectx/face/yolo11n.pt"

# ==== Load Models ====
print("[INFO] Loading YOLOv11 and FaceNet...")
yolo = YOLO(YOLO_MODEL_PATH)
facenet = InceptionResnetV1(pretrained='vggface2').eval()

# ==== Preprocessing ====
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def extract_face(img):
    results = yolo(img, verbose=False)[0]
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face = img[y1:y2, x1:x2]
        if face.shape[0] >= 40 and face.shape[1] >= 40:
            return face
    return None

def get_embedding(face_img):
    face_tensor = transform(face_img).unsqueeze(0)
    with torch.no_grad():
        emb = facenet(face_tensor)
    return emb.squeeze().numpy()

# ==== Load Data ====
X = []
y = []

print("[INFO] Loading and processing images...")
for person in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_path):
        continue
    for img_name in tqdm(os.listdir(person_path), desc=f"Processing {person}"):
        path = os.path.join(person_path, img_name)
        img = cv2.imread(path)
        if img is None:
            continue
        face = extract_face(img)
        if face is None:
            continue
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        pil_face = Image.fromarray(face_rgb)
        embedding = get_embedding(pil_face)
        X.append(embedding)
        y.append(person)

# ==== Train/Test Split ====
le = LabelEncoder()
y_enc = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.3, random_state=42)

# ==== Train Model ====
clf = SVC(kernel='linear', probability=True)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# ==== Evaluation Report ====
print("[INFO] Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ==== Confusion Matrix ====
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 6))
sns.heatmap(cm, annot=True, xticklabels=le.classes_, yticklabels=le.classes_, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

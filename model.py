from ultralytics import YOLO
import cv2

# Load YOLOv11 model
model = YOLO('yolo11n.pt')  # replace with your model path

# Read the image
image_path = 'image.jpg'
img = cv2.imread(image_path)

# Run inference
results = model(image_path)

# Extract and crop faces
for box in results[0].boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    face = img[y1:y2, x1:x2]

    # Optional: Show or save the face
    cv2.imshow("Face", face)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

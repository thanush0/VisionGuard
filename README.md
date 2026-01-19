# 🎯 Computer Vision System

**Production-ready multi-person face recognition, pose estimation, and action recognition system**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage Examples](#usage-examples)
- [Project Structure](#project-structure)
- [Security & Privacy](#security--privacy)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## 🎬 Overview

A comprehensive, production-ready computer vision system that combines state-of-the-art deep learning models for:

- **Multi-person Face Recognition**: Detect and identify multiple people simultaneously
- **Real-time Pose Estimation**: Track body landmarks with MediaPipe
- **Action Recognition**: ML-based activity classification using LSTM networks
- **Person Tracking**: Robust multi-person tracking across video frames

### Key Highlights

✅ **Production-Ready**: Error handling, logging, configuration management  
✅ **Multi-Person Support**: Track and identify multiple people simultaneously  
✅ **Real-Time Performance**: Optimized for webcam and video processing  
✅ **Privacy-Focused**: GDPR/CCPA compliant architecture  
✅ **Extensible**: Modular design for easy customization  
✅ **Well-Tested**: Comprehensive test suite with pytest  

---

## 🚀 Features

### Face Recognition
- **YOLOv11** for fast and accurate face detection
- **FaceNet** (InceptionResnetV1) for 512-D face embeddings
- **SVM Classifier** for identity recognition
- Confidence-based unknown person detection
- Quality assessment (blur, brightness)

### Pose Estimation
- **MediaPipe Pose** for 33 body landmarks
- Real-time skeleton tracking
- Normalized features for ML models
- Configurable model complexity

### Action Recognition
- **LSTM-based** temporal modeling
- Supports custom action classes
- Rule-based fallback system
- Sequence-based classification

### Person Tracking
- **IoU-based tracking** across frames
- Face-pose-action association
- Confirmed/unconfirmed track management
- Stale track removal

### Additional Features
- **Image Enhancement**: Real-ESRGAN super-resolution (optional)
- **Configuration Management**: YAML-based configuration
- **Logging System**: Structured logging with rotation
- **Error Handling**: Graceful failure with informative messages
- **Testing**: Comprehensive pytest test suite


## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster processing

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/cv-system.git
cd cv-system
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Install production dependencies
pip install -r requirements.txt

# For development
pip install -r requirements-dev.txt
```

### Step 4: Download Pre-trained Models

```bash
# Download YOLOv11 model (if not already present)
# Place yolo11n.pt in project root
```

### Step 5: Create Required Directories

```bash
mkdir -p dataset models logs output temp
```

---

## ⚡ Quick Start

### 1. Collect Face Data

```bash
python -m src.scripts.collect_faces
```

Follow prompts to capture face images for each person.

### 2. Train Face Recognition Model

```bash
python -m src.scripts.train_face_recognizer
```

### 3. Run Real-time System

```bash
python -m src.scripts.run_system
```

Press 'q' to quit, 's' to save frame.

---

## ⚙️ Configuration

All settings are in `config/config.yaml`. Key sections:

### Camera Settings

```yaml
camera:
  device_id: 0          # 0 for default webcam
  width: 640
  height: 480
  fps: 30
```

### Face Recognition

```yaml
face_recognition:
  confidence_threshold: 0.70   # Minimum confidence for recognition
  unknown_threshold: 0.60      # Below this = "Unknown"
  use_gpu: true
```

### Action Recognition

```yaml
action_recognition:
  enabled: true
  mode: "ml"                   # "ml" or "rule_based"
  sequence_length: 30          # Frames for LSTM
  classes:
    - "Standing"
    - "Sitting"
    - "Walking"
    - "Waving"
```

### Security & Privacy

```yaml
security:
  store_embeddings_only: true  # Don't store raw images
  data_retention_days: 90
  require_consent: true
```

See full configuration in `config/config.yaml`.

---

## 💻 Usage Examples

### Example 1: Basic Face Recognition

```python
from src.core.face_recognizer import FaceRecognizer
import cv2

# Initialize recognizer
recognizer = FaceRecognizer(
    yolo_model_path="yolo11n.pt",
    face_classifier_path="models/face_classifier.pkl",
    label_encoder_path="models/label_encoder.pkl"
)

# Process frame
frame = cv2.imread("test_image.jpg")
faces = recognizer.process_frame(frame)

# Visualize
result = recognizer.visualize_results(frame, faces)
cv2.imshow("Results", result)
cv2.waitKey(0)
```

### Example 2: Integrated System

```python
from src.core.integrated_system import IntegratedSystem

# Initialize system
system = IntegratedSystem(config_path="config/config.yaml")

# Run with camera
system.run_camera()

# Or process video
system.process_video("input.mp4", "output.mp4")
```

### Example 3: Multi-Person Tracking

```python
from src.core.person_tracker import PersonTracker
from src.core.face_recognizer import FaceRecognizer

recognizer = FaceRecognizer(...)
tracker = PersonTracker(max_age=30, min_hits=3)

# Process video frames
for frame in video_frames:
    # Detect faces
    faces = recognizer.detect_faces(frame)
    
    # Track persons
    persons = tracker.update(faces, poses=[])
    
    # Each person has: face, pose, action, identity
    for person in persons:
        print(f"{person.identity} is {person.action}")
```

### Example 4: Training Custom Action Recognition

```python
from src.core.action_recognizer import ActionLSTM, ActionTrainer
import torch

# Create model
model = ActionLSTM(
    input_size=66,
    hidden_size=128,
    num_classes=7
)

# Create trainer
trainer = ActionTrainer(model, learning_rate=0.001)

# Train
for epoch in range(100):
    train_loss = trainer.train_epoch(train_loader)
    val_loss, val_acc = trainer.evaluate(val_loader)
    print(f"Epoch {epoch}: Loss={train_loss:.3f}, Val Acc={val_acc:.3f}")
```

---

## 📁 Project Structure

```
cv-system/
├── config/              # Configuration files
├── src/
│   ├── config/         # Config management
│   ├── utils/          # Utility modules
│   ├── core/           # Core business logic
│   └── scripts/        # Executable scripts
├── tests/              # Test suite
├── docs/               # Documentation
├── dataset/            # Training data (gitignored)
├── models/             # Trained models (gitignored)
├── requirements.txt
└── README.md
```

---

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html
```

---

## 🔒 Security & Privacy

This system handles **biometric data** (faces) and must comply with data protection regulations.

### Key Privacy Features

- ✅ Store embeddings only, not raw images
- ✅ Configurable data retention periods
- ✅ Anonymized logging
- ✅ Consent management
- ✅ GDPR/CCPA compliance ready

### Recommendations

1. Display privacy notice to users
2. Obtain explicit consent before capturing data
3. Implement data deletion requests
4. Regular security audits
5. Encrypt sensitive data

See `docs/SECURITY_PRIVACY.md` for complete documentation.


## 🐛 Troubleshooting

### Camera Not Opening

```bash
# Check available cameras
python -c "import cv2; print([cv2.VideoCapture(i).isOpened() for i in range(5)])"

# Try different device_id in config
camera:
  device_id: 1  # Try 1, 2, etc.
```

### Out of Memory (GPU)

```yaml
# Reduce batch size or use CPU
face_recognition:
  use_gpu: false
```

### Models Not Found

```bash
# Ensure models directory exists
mkdir -p models

# Train models first
python -m src.scripts.train_face_recognizer
```

### Low FPS

- Reduce camera resolution
- Enable frame skipping
- Use GPU if available
- Disable pose estimation if not needed

---

## 📄 License

MIT License

---

## 🙏 Acknowledgments

- **YOLOv11**: Ultralytics
- **FaceNet**: facenet-pytorch
- **MediaPipe**: Google
- **Real-ESRGAN**: Xintao Wang et al.

---

## 📞 Support

For issues and questions, please open a GitHub issue.

---

<div align="center">
  <strong>Built for computer vision projects and research</strong>
</div>

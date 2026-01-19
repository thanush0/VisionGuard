# 🚀 Get Started Guide

Quick setup guide to get the system running.

---

## Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd cv-system

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Step 1: Collect Face Data

```bash
python -m src.scripts.collect_faces
```

Enter name and capture 100 face images.

### Step 2: Train Model

```bash
python -m src.scripts.train_face_recognizer
```

### Step 3: Run System

```bash
python -m src.scripts.run_system
```

Press **'q'** to quit, **'s'** to save frame.

---

## Configuration

Edit `config/config.yaml` to customize settings:

- Camera device ID
- Confidence thresholds
- Enable/disable features
- Action recognition classes

---

## Troubleshooting

**Camera not working?**
```yaml
# Try different camera ID in config/config.yaml
camera:
  device_id: 1  # or 2, 3, etc.
```

**Low FPS?**
```yaml
# Disable pose estimation
pose_estimation:
  enabled: false
```

---

For full documentation, see [README.md](README.md)

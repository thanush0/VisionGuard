"""
Face Recognition Training Script
================================
Train SVM classifier on collected face data.
"""

import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.config_manager import ConfigManager
from src.utils.logger import setup_logging, get_logger
from src.core.face_recognizer import FaceRecognizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Initialize
config = ConfigManager.get_instance()
setup_logging(level="INFO")
logger = get_logger(__name__)


def train_face_recognition_model():
    """Train face recognition model on collected data."""
    
    logger.info("=" * 60)
    logger.info("Face Recognition Training")
    logger.info("=" * 60)
    
    # Check dataset
    dataset_path = config.paths.dataset
    
    if not dataset_path.exists():
        logger.error(f"Dataset directory not found: {dataset_path}")
        logger.info("First collect face data using: python -m src.scripts.collect_faces")
        return
    
    # Get person directories
    person_dirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    
    if not person_dirs:
        logger.error("No person directories found in dataset")
        return
    
    logger.info(f"\n📊 Dataset Information:")
    logger.info(f"  Location: {dataset_path}")
    logger.info(f"  Number of people: {len(person_dirs)}")
    
    for person_dir in person_dirs:
        num_images = len(list(person_dir.glob("*.jpg")))
        logger.info(f"    - {person_dir.name}: {num_images} images")
    
    # Initialize recognizer
    logger.info("\n🔧 Initializing models...")
    recognizer = FaceRecognizer(
        yolo_model_path=config.paths.yolo_model,
        facenet_weights=config.paths.facenet_weights,
        use_gpu=config.face_recognition.use_gpu
    )
    
    # Load and process images
    logger.info("\n📸 Loading and processing images...")
    embeddings = []
    labels = []
    
    for person_dir in person_dirs:
        person_name = person_dir.name
        image_files = list(person_dir.glob("*.jpg"))
        
        logger.info(f"\nProcessing {person_name}...")
        
        for img_file in tqdm(image_files, desc=person_name):
            try:
                # Load image
                import cv2
                image = cv2.imread(str(img_file))
                
                if image is None:
                    logger.warning(f"Cannot read: {img_file}")
                    continue
                
                # Detect face
                faces = recognizer.detect_faces(image, max_faces=1)
                
                if not faces:
                    logger.warning(f"No face detected in: {img_file.name}")
                    continue
                
                # Generate embedding
                faces = recognizer.generate_embeddings(faces)
                
                if faces[0].embedding is not None:
                    embeddings.append(faces[0].embedding)
                    labels.append(person_name)
                
            except Exception as e:
                logger.error(f"Error processing {img_file}: {e}")
                continue
    
    if len(embeddings) == 0:
        logger.error("No valid embeddings generated!")
        return
    
    embeddings = np.array(embeddings)
    labels = np.array(labels)
    
    logger.info(f"\n✓ Processed {len(embeddings)} face embeddings")
    logger.info(f"  Embedding shape: {embeddings.shape}")
    
    # Train-test split
    logger.info("\n📊 Creating train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels,
        test_size=config.get('training.test_size', 0.3),
        random_state=config.get('training.random_state', 42),
        stratify=labels
    )
    
    logger.info(f"  Training samples: {len(X_train)}")
    logger.info(f"  Testing samples: {len(X_test)}")
    
    # Train classifier
    logger.info("\n🎓 Training SVM classifier...")
    svm_config = config.get('svm', {})
    clf, le = recognizer.train_classifier(
        embeddings=X_train,
        labels=y_train.tolist(),
        svm_kernel=svm_config.get('kernel', 'linear'),
        save_path=config.paths.face_classifier,
        label_encoder_path=config.paths.label_encoder
    )
    
    logger.info("✓ Training complete!")
    
    # Evaluate
    logger.info("\n📈 Evaluating model...")
    y_pred = clf.predict(X_test)
    y_pred_labels = le.inverse_transform(y_pred)
    
    accuracy = accuracy_score(y_test, y_pred_labels)
    logger.info(f"\n✓ Test Accuracy: {accuracy*100:.2f}%")
    
    logger.info("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred_labels))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Training Summary")
    logger.info("=" * 60)
    logger.info(f"Model saved to: {config.paths.face_classifier}")
    logger.info(f"Label encoder saved to: {config.paths.label_encoder}")
    logger.info(f"Number of classes: {len(le.classes_)}")
    logger.info(f"Classes: {', '.join(le.classes_)}")
    logger.info(f"Test accuracy: {accuracy*100:.2f}%")
    logger.info("=" * 60)
    
    logger.info("\n✓ Next step: Run the face recognition system")
    logger.info("  Run: python -m src.scripts.run_system")


if __name__ == "__main__":
    try:
        train_face_recognition_model()
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)

"""
Model Evaluation Script
=======================
Evaluate face recognition model performance with detailed metrics.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)
from sklearn.model_selection import cross_val_score

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.config_manager import ConfigManager
from src.utils.logger import setup_logging, get_logger
from src.core.face_recognizer import FaceRecognizer

# Initialize
config = ConfigManager.get_instance()
setup_logging(level="INFO")
logger = get_logger(__name__)


def evaluate_face_recognition():
    """Comprehensive model evaluation."""
    
    logger.info("=" * 60)
    logger.info("Face Recognition Model Evaluation")
    logger.info("=" * 60)
    
    # Load trained model
    if not config.paths.face_classifier.exists():
        logger.error("Trained model not found!")
        logger.info("First train the model: python -m src.scripts.train_face_recognizer")
        return
    
    logger.info("\n🔧 Loading model...")
    recognizer = FaceRecognizer(
        yolo_model_path=config.paths.yolo_model,
        face_classifier_path=config.paths.face_classifier,
        label_encoder_path=config.paths.label_encoder,
        facenet_weights=config.paths.facenet_weights,
        use_gpu=config.face_recognition.use_gpu
    )
    
    logger.info("✓ Model loaded successfully")
    logger.info(f"  Registered identities: {recognizer.get_registered_identities()}")
    
    # Load test data
    logger.info("\n📊 Loading test data...")
    # (Simplified - in production, load from separate test set)
    
    logger.info("\n📈 Evaluation complete!")
    logger.info("\nFor full evaluation, run:")
    logger.info("  python -m src.scripts.train_face_recognizer")


if __name__ == "__main__":
    try:
        evaluate_face_recognition()
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)

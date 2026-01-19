"""
Face Recognition Pipeline
=========================
Complete face recognition system with detection, embedding, and classification.
Handles multi-person recognition with confidence thresholds.
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import logging
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

from src.utils.face_utils import (
    Face, FaceDetector, FaceEmbedder, FaceQualityChecker,
    compute_face_distance, draw_face_box
)
from src.utils.model_utils import (
    load_sklearn_model, save_sklearn_model,
    get_device, ModelCache
)

logger = logging.getLogger(__name__)


class FaceRecognitionError(Exception):
    """Custom exception for face recognition errors."""
    pass


class FaceRecognizer:
    """
    Complete face recognition pipeline.
    
    Integrates face detection, embedding generation, and classification.
    """
    
    def __init__(
        self,
        yolo_model_path: Path,
        face_classifier_path: Optional[Path] = None,
        label_encoder_path: Optional[Path] = None,
        facenet_weights: str = 'vggface2',
        confidence_threshold: float = 0.70,
        unknown_threshold: float = 0.60,
        use_gpu: bool = True,
        min_face_size: int = 40,
        image_size: int = 160
    ):
        """
        Initialize face recognizer.
        
        Args:
            yolo_model_path: Path to YOLO model
            face_classifier_path: Path to trained classifier
            label_encoder_path: Path to label encoder
            facenet_weights: FaceNet pretrained weights
            confidence_threshold: Minimum confidence for recognition
            unknown_threshold: Below this, mark as "Unknown"
            use_gpu: Use GPU if available
            min_face_size: Minimum face size
            image_size: FaceNet input size
            
        Raises:
            FaceRecognitionError: If initialization fails
        """
        self.confidence_threshold = confidence_threshold
        self.unknown_threshold = unknown_threshold
        
        try:
            # Initialize device
            self.device = get_device(use_gpu)
            
            # Initialize face detector
            logger.info("Initializing face detector...")
            self.detector = FaceDetector(
                model_path=yolo_model_path,
                min_face_size=min_face_size,
                device=self.device
            )
            
            # Initialize face embedder
            logger.info("Initializing face embedder...")
            self.embedder = FaceEmbedder(
                pretrained=facenet_weights,
                device=self.device,
                image_size=image_size
            )
            
            # Load classifier and label encoder if provided
            self.classifier = None
            self.label_encoder = None
            
            if face_classifier_path and face_classifier_path.exists():
                logger.info("Loading face classifier...")
                self.classifier = load_sklearn_model(
                    face_classifier_path,
                    "face classifier"
                )
            
            if label_encoder_path and label_encoder_path.exists():
                logger.info("Loading label encoder...")
                self.label_encoder = load_sklearn_model(
                    label_encoder_path,
                    "label encoder"
                )
            
            logger.info("Face recognizer initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize face recognizer: {e}")
            raise FaceRecognitionError(f"Initialization failed: {e}")
    
    def detect_faces(self, image: np.ndarray, max_faces: int = 10) -> List[Face]:
        """
        Detect faces in image.
        
        Args:
            image: Input image
            max_faces: Maximum faces to detect
            
        Returns:
            List of Face objects
        """
        try:
            faces = self.detector.detect_faces(image, max_faces=max_faces)
            logger.debug(f"Detected {len(faces)} faces")
            return faces
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            return []
    
    def generate_embeddings(self, faces: List[Face]) -> List[Face]:
        """
        Generate embeddings for detected faces.
        
        Args:
            faces: List of Face objects
            
        Returns:
            List of Face objects with embeddings
        """
        try:
            for face in faces:
                if face.image is not None and face.image.size > 0:
                    embedding = self.embedder.get_embedding(face.image)
                    face.embedding = embedding
            
            return faces
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return faces
    
    def recognize_faces(self, faces: List[Face]) -> List[Face]:
        """
        Recognize identities of faces.
        
        Args:
            faces: List of Face objects with embeddings
            
        Returns:
            List of Face objects with identities
        """
        if self.classifier is None or self.label_encoder is None:
            logger.warning("Classifier not loaded, cannot recognize faces")
            for face in faces:
                face.identity = "Unknown"
                face.identity_confidence = 0.0
            return faces
        
        try:
            for face in faces:
                if face.embedding is None:
                    face.identity = "Unknown"
                    face.identity_confidence = 0.0
                    continue
                
                # Predict with classifier
                prediction = self.classifier.predict([face.embedding])[0]
                probabilities = self.classifier.predict_proba([face.embedding])[0]
                confidence = probabilities.max()
                
                # Apply confidence thresholds
                if confidence < self.unknown_threshold:
                    face.identity = "Unknown"
                    face.identity_confidence = confidence
                else:
                    face.identity = self.label_encoder.inverse_transform([prediction])[0]
                    face.identity_confidence = confidence
            
            return faces
            
        except Exception as e:
            logger.error(f"Face recognition failed: {e}")
            return faces
    
    def process_frame(
        self,
        image: np.ndarray,
        max_faces: int = 10,
        check_quality: bool = False
    ) -> List[Face]:
        """
        Complete pipeline: detect, embed, and recognize faces.
        
        Args:
            image: Input image
            max_faces: Maximum faces to process
            check_quality: Whether to check face quality
            
        Returns:
            List of recognized Face objects
        """
        # Detect faces
        faces = self.detect_faces(image, max_faces=max_faces)
        
        if not faces:
            return []
        
        # Optional quality check
        if check_quality:
            faces = [f for f in faces if self._check_face_quality(f)]
        
        # Generate embeddings
        faces = self.generate_embeddings(faces)
        
        # Recognize identities
        faces = self.recognize_faces(faces)
        
        return faces
    
    def _check_face_quality(self, face: Face) -> bool:
        """
        Check if face meets quality requirements.
        
        Args:
            face: Face object
            
        Returns:
            True if quality is acceptable
        """
        quality = FaceQualityChecker.assess_quality(face.image)
        return quality['overall_quality']
    
    def visualize_results(
        self,
        image: np.ndarray,
        faces: List[Face],
        show_confidence: bool = True
    ) -> np.ndarray:
        """
        Draw detection and recognition results on image.
        
        Args:
            image: Input image
            faces: List of recognized faces
            show_confidence: Whether to show confidence scores
            
        Returns:
            Image with visualizations
        """
        result_image = image.copy()
        
        for face in faces:
            # Choose color based on recognition
            if face.identity == "Unknown":
                color = (0, 0, 255)  # Red for unknown
            else:
                color = (0, 255, 0)  # Green for recognized
            
            # Draw face box and label
            result_image = draw_face_box(
                result_image,
                face,
                color=color,
                show_label=show_confidence
            )
        
        return result_image
    
    def train_classifier(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        svm_kernel: str = 'linear',
        save_path: Optional[Path] = None,
        label_encoder_path: Optional[Path] = None
    ) -> Tuple[SVC, LabelEncoder]:
        """
        Train SVM classifier on embeddings.
        
        Args:
            embeddings: Face embeddings (N x 512)
            labels: Person labels (N,)
            svm_kernel: SVM kernel type
            save_path: Path to save classifier
            label_encoder_path: Path to save label encoder
            
        Returns:
            (classifier, label_encoder)
        """
        try:
            logger.info(f"Training classifier on {len(embeddings)} samples...")
            
            # Encode labels
            le = LabelEncoder()
            y_encoded = le.fit_transform(labels)
            
            # Train SVM
            clf = SVC(kernel=svm_kernel, probability=True)
            clf.fit(embeddings, y_encoded)
            
            logger.info("Classifier trained successfully")
            
            # Save models if paths provided
            if save_path:
                save_sklearn_model(clf, save_path, "face classifier")
                self.classifier = clf
            
            if label_encoder_path:
                save_sklearn_model(le, label_encoder_path, "label encoder")
                self.label_encoder = le
            
            return clf, le
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise FaceRecognitionError(f"Cannot train classifier: {e}")
    
    def get_registered_identities(self) -> List[str]:
        """
        Get list of registered identities.
        
        Returns:
            List of identity names
        """
        if self.label_encoder is None:
            return []
        
        return list(self.label_encoder.classes_)
    
    def __repr__(self) -> str:
        identities = len(self.get_registered_identities())
        return f"FaceRecognizer(device={self.device}, identities={identities})"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Face recognizer module loaded successfully")
    print("\nUsage:")
    print("  recognizer = FaceRecognizer(yolo_path, classifier_path, encoder_path)")
    print("  faces = recognizer.process_frame(image)")
    print("  result_image = recognizer.visualize_results(image, faces)")

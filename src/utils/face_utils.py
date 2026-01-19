"""
Face Processing Utilities
=========================
Reusable functions for face detection, recognition, and embedding generation.
Eliminates code duplication across the project.
"""

import cv2
import torch
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import logging

from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class FaceDetectionError(Exception):
    """Custom exception for face detection errors."""
    pass


class FaceRecognitionError(Exception):
    """Custom exception for face recognition errors."""
    pass


class Face:
    """
    Data class representing a detected face.
    
    Attributes:
        bbox: Bounding box coordinates (x1, y1, x2, y2)
        confidence: Detection confidence score
        image: Cropped face image (numpy array)
        embedding: Face embedding vector (if computed)
        identity: Recognized person name (if recognized)
        identity_confidence: Recognition confidence score
    """
    
    def __init__(
        self,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        image: np.ndarray,
        embedding: Optional[np.ndarray] = None,
        identity: Optional[str] = None,
        identity_confidence: Optional[float] = None
    ):
        self.bbox = bbox
        self.confidence = confidence
        self.image = image
        self.embedding = embedding
        self.identity = identity
        self.identity_confidence = identity_confidence
    
    @property
    def x1(self) -> int:
        return self.bbox[0]
    
    @property
    def y1(self) -> int:
        return self.bbox[1]
    
    @property
    def x2(self) -> int:
        return self.bbox[2]
    
    @property
    def y2(self) -> int:
        return self.bbox[3]
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1
    
    @property
    def center(self) -> Tuple[int, int]:
        """Get center point of face."""
        return (self.x1 + self.width // 2, self.y1 + self.height // 2)
    
    @property
    def area(self) -> int:
        """Get face area in pixels."""
        return self.width * self.height
    
    def is_valid(self, min_size: int = 40) -> bool:
        """
        Check if face meets minimum size requirements.
        
        Args:
            min_size: Minimum dimension in pixels
            
        Returns:
            True if face is valid
        """
        return self.width >= min_size and self.height >= min_size
    
    def __repr__(self) -> str:
        identity_str = f", identity='{self.identity}'" if self.identity else ""
        return f"Face(bbox={self.bbox}, confidence={self.confidence:.2f}{identity_str})"


class FaceDetector:
    """
    Face detector using YOLO.
    
    Handles face detection with configurable parameters and error handling.
    """
    
    def __init__(
        self,
        model_path: Path,
        confidence_threshold: float = 0.5,
        min_face_size: int = 40,
        device: Optional[str] = None
    ):
        """
        Initialize face detector.
        
        Args:
            model_path: Path to YOLO model file
            confidence_threshold: Minimum detection confidence
            min_face_size: Minimum face dimension in pixels
            device: Device to use ('cuda', 'cpu', or None for auto)
            
        Raises:
            FaceDetectionError: If model cannot be loaded
        """
        self.confidence_threshold = confidence_threshold
        self.min_face_size = min_face_size
        
        try:
            logger.info(f"Loading YOLO model from: {model_path}")
            self.model = YOLO(str(model_path))
            
            if device is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.device = device
            
            logger.info(f"YOLO model loaded successfully on {device}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise FaceDetectionError(f"Cannot load YOLO model from {model_path}: {e}")
    
    def detect_faces(
        self,
        image: np.ndarray,
        max_faces: int = 10
    ) -> List[Face]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image (BGR format)
            max_faces: Maximum number of faces to detect
            
        Returns:
            List of Face objects
            
        Raises:
            FaceDetectionError: If detection fails
        """
        if image is None or image.size == 0:
            raise FaceDetectionError("Invalid input image")
        
        try:
            # Run YOLO detection
            results = self.model(image, verbose=False)[0]
            
            faces = []
            for box in results.boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                confidence = float(box.conf[0].cpu().numpy())
                
                # Filter by confidence
                if confidence < self.confidence_threshold:
                    continue
                
                # Extract face region
                face_img = image[y1:y2, x1:x2]
                
                # Create Face object
                face = Face(
                    bbox=(x1, y1, x2, y2),
                    confidence=confidence,
                    image=face_img
                )
                
                # Validate face size
                if face.is_valid(self.min_face_size):
                    faces.append(face)
                    
                    if len(faces) >= max_faces:
                        break
            
            logger.debug(f"Detected {len(faces)} faces")
            return faces
            
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            raise FaceDetectionError(f"Detection error: {e}")
    
    def extract_largest_face(self, image: np.ndarray) -> Optional[Face]:
        """
        Extract the largest face from an image.
        
        Args:
            image: Input image
            
        Returns:
            Face object or None if no face detected
        """
        faces = self.detect_faces(image, max_faces=10)
        
        if not faces:
            return None
        
        # Return face with largest area
        return max(faces, key=lambda f: f.area)


class FaceEmbedder:
    """
    Face embedding generator using FaceNet.
    
    Converts face images to 512-dimensional embedding vectors.
    """
    
    def __init__(
        self,
        pretrained: str = 'vggface2',
        device: Optional[str] = None,
        image_size: int = 160
    ):
        """
        Initialize face embedder.
        
        Args:
            pretrained: Pretrained model ('vggface2' or 'casia-webface')
            device: Device to use ('cuda', 'cpu', or None for auto)
            image_size: Input image size for FaceNet
            
        Raises:
            FaceRecognitionError: If model cannot be loaded
        """
        self.image_size = image_size
        
        try:
            logger.info(f"Loading FaceNet model (pretrained={pretrained})")
            self.model = InceptionResnetV1(pretrained=pretrained).eval()
            
            if device is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.device = device
            self.model = self.model.to(device)
            
            # Define preprocessing transform
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])
            
            logger.info(f"FaceNet model loaded successfully on {device}")
        except Exception as e:
            logger.error(f"Failed to load FaceNet model: {e}")
            raise FaceRecognitionError(f"Cannot load FaceNet model: {e}")
    
    def get_embedding(self, face_image: np.ndarray) -> np.ndarray:
        """
        Generate embedding for a face image.
        
        Args:
            face_image: Face image (BGR format)
            
        Returns:
            512-dimensional embedding vector
            
        Raises:
            FaceRecognitionError: If embedding generation fails
        """
        try:
            # Convert BGR to RGB
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(face_rgb)
            
            # Apply transforms
            face_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Generate embedding
            with torch.no_grad():
                embedding = self.model(face_tensor)
            
            # Convert to numpy array
            embedding_np = embedding.squeeze().cpu().numpy()
            
            return embedding_np
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise FaceRecognitionError(f"Cannot generate embedding: {e}")
    
    def get_embeddings_batch(self, face_images: List[np.ndarray]) -> np.ndarray:
        """
        Generate embeddings for multiple faces (batch processing).
        
        Args:
            face_images: List of face images
            
        Returns:
            Array of embeddings (N x 512)
        """
        if not face_images:
            return np.array([])
        
        try:
            # Prepare batch
            batch = []
            for face_img in face_images:
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(face_rgb)
                face_tensor = self.transform(pil_image)
                batch.append(face_tensor)
            
            # Stack into batch tensor
            batch_tensor = torch.stack(batch).to(self.device)
            
            # Generate embeddings
            with torch.no_grad():
                embeddings = self.model(batch_tensor)
            
            # Convert to numpy
            embeddings_np = embeddings.cpu().numpy()
            
            return embeddings_np
            
        except Exception as e:
            logger.error(f"Batch embedding generation failed: {e}")
            raise FaceRecognitionError(f"Cannot generate batch embeddings: {e}")


class FaceQualityChecker:
    """
    Assess face image quality for recognition.
    
    Checks for blur, brightness, and pose issues.
    """
    
    @staticmethod
    def check_blur(image: np.ndarray, threshold: float = 100.0) -> Tuple[bool, float]:
        """
        Check if image is too blurry.
        
        Args:
            image: Input image
            threshold: Blur threshold (higher = less blur tolerance)
            
        Returns:
            (is_sharp, blur_score)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate Laplacian variance (measure of blur)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        is_sharp = laplacian_var >= threshold
        return is_sharp, laplacian_var
    
    @staticmethod
    def check_brightness(
        image: np.ndarray,
        min_brightness: float = 30.0,
        max_brightness: float = 225.0
    ) -> Tuple[bool, float]:
        """
        Check if image brightness is acceptable.
        
        Args:
            image: Input image
            min_brightness: Minimum acceptable brightness
            max_brightness: Maximum acceptable brightness
            
        Returns:
            (is_acceptable, brightness_value)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        brightness = np.mean(gray)
        is_acceptable = min_brightness <= brightness <= max_brightness
        
        return is_acceptable, brightness
    
    @staticmethod
    def assess_quality(
        image: np.ndarray,
        blur_threshold: float = 100.0,
        min_brightness: float = 30.0,
        max_brightness: float = 225.0
    ) -> Dict[str, Any]:
        """
        Comprehensive quality assessment.
        
        Args:
            image: Input image
            blur_threshold: Blur threshold
            min_brightness: Minimum brightness
            max_brightness: Maximum brightness
            
        Returns:
            Dictionary with quality metrics
        """
        is_sharp, blur_score = FaceQualityChecker.check_blur(image, blur_threshold)
        is_bright_ok, brightness = FaceQualityChecker.check_brightness(
            image, min_brightness, max_brightness
        )
        
        quality = {
            'is_sharp': is_sharp,
            'blur_score': blur_score,
            'is_brightness_ok': is_bright_ok,
            'brightness': brightness,
            'overall_quality': is_sharp and is_bright_ok
        }
        
        return quality


def compute_face_distance(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Compute Euclidean distance between two face embeddings.
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
        
    Returns:
        Distance value (0 = identical, higher = more different)
    """
    return np.linalg.norm(embedding1 - embedding2)


def compute_face_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Compute cosine similarity between two face embeddings.
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
        
    Returns:
        Similarity score (1 = identical, -1 = opposite)
    """
    dot_product = np.dot(embedding1, embedding2)
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def draw_face_box(
    image: np.ndarray,
    face: Face,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_label: bool = True
) -> np.ndarray:
    """
    Draw bounding box and label on face.
    
    Args:
        image: Input image
        face: Face object
        color: Box color (BGR)
        thickness: Line thickness
        show_label: Whether to show identity label
        
    Returns:
        Image with drawn box
    """
    img = image.copy()
    
    # Draw rectangle
    cv2.rectangle(img, (face.x1, face.y1), (face.x2, face.y2), color, thickness)
    
    # Draw label
    if show_label and face.identity:
        label = face.identity
        if face.identity_confidence is not None:
            label += f" ({face.identity_confidence*100:.1f}%)"
        
        # Calculate label position
        label_y = face.y1 - 10 if face.y1 > 30 else face.y1 + 20
        
        # Draw label background
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            img,
            (face.x1, label_y - text_height - 5),
            (face.x1 + text_width, label_y + 5),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            img,
            label,
            (face.x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
    
    return img


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    print("Face utilities module loaded successfully")
    print("\nAvailable classes:")
    print("  - Face: Data class for detected faces")
    print("  - FaceDetector: YOLO-based face detection")
    print("  - FaceEmbedder: FaceNet-based embedding generation")
    print("  - FaceQualityChecker: Face quality assessment")
    print("\nAvailable functions:")
    print("  - compute_face_distance()")
    print("  - compute_face_similarity()")
    print("  - draw_face_box()")

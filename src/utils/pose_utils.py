"""
Pose Estimation Utilities
=========================
Functions for pose detection, landmark extraction, and action recognition.
Uses MediaPipe for robust pose estimation.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


class PoseEstimationError(Exception):
    """Custom exception for pose estimation errors."""
    pass


@dataclass
class PoseLandmarks:
    """
    Container for pose landmarks.
    
    Attributes:
        landmarks: List of 33 pose landmarks (x, y, z, visibility)
        timestamp: Frame timestamp
        person_id: Associated person ID (if available)
    """
    landmarks: np.ndarray  # Shape: (33, 4)
    timestamp: float
    person_id: Optional[int] = None
    
    def get_landmark(self, idx: int) -> Tuple[float, float, float, float]:
        """Get specific landmark by index."""
        return tuple(self.landmarks[idx])
    
    def get_xy(self, idx: int) -> Tuple[float, float]:
        """Get x, y coordinates of landmark."""
        return self.landmarks[idx, 0], self.landmarks[idx, 1]
    
    def to_array(self) -> np.ndarray:
        """Convert to numpy array for ML processing."""
        return self.landmarks.flatten()


class PoseEstimator:
    """
    Pose estimator using MediaPipe.
    
    Detects and tracks body pose landmarks in real-time.
    """
    
    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        enable_segmentation: bool = False
    ):
        """
        Initialize pose estimator.
        
        Args:
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            model_complexity: Model complexity (0=lite, 1=full, 2=heavy)
            smooth_landmarks: Enable landmark smoothing
            enable_segmentation: Enable body segmentation mask
            
        Raises:
            PoseEstimationError: If initialization fails
        """
        try:
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=model_complexity,
                smooth_landmarks=smooth_landmarks,
                enable_segmentation=enable_segmentation,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )
            
            logger.info("Pose estimator initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize pose estimator: {e}")
            raise PoseEstimationError(f"Cannot initialize pose estimator: {e}")
    
    def estimate_pose(
        self,
        image: np.ndarray,
        timestamp: float = 0.0
    ) -> Optional[PoseLandmarks]:
        """
        Estimate pose from image.
        
        Args:
            image: Input image (BGR format)
            timestamp: Frame timestamp
            
        Returns:
            PoseLandmarks object or None if no pose detected
        """
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process image
            results = self.pose.process(image_rgb)
            
            if results.pose_landmarks:
                # Extract landmarks
                landmarks = []
                for lm in results.pose_landmarks.landmark:
                    landmarks.append([lm.x, lm.y, lm.z, lm.visibility])
                
                landmarks_array = np.array(landmarks, dtype=np.float32)
                
                return PoseLandmarks(
                    landmarks=landmarks_array,
                    timestamp=timestamp
                )
            
            return None
            
        except Exception as e:
            logger.error(f"Pose estimation failed: {e}")
            return None
    
    def draw_landmarks(
        self,
        image: np.ndarray,
        pose_landmarks: PoseLandmarks,
        draw_connections: bool = True
    ) -> np.ndarray:
        """
        Draw pose landmarks on image.
        
        Args:
            image: Input image
            pose_landmarks: Detected pose landmarks
            draw_connections: Whether to draw skeleton connections
            
        Returns:
            Image with drawn landmarks
        """
        img = image.copy()
        
        # Convert landmarks back to MediaPipe format
        mp_landmarks = mp.solutions.pose.PoseLandmark
        landmarks_list = self.mp_pose.PoseLandmarks()
        
        for lm_data in pose_landmarks.landmarks:
            landmark = landmarks_list.landmark.add()
            landmark.x = lm_data[0]
            landmark.y = lm_data[1]
            landmark.z = lm_data[2]
            landmark.visibility = lm_data[3]
        
        # Draw landmarks
        if draw_connections:
            self.mp_drawing.draw_landmarks(
                img,
                landmarks_list,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )
        else:
            self.mp_drawing.draw_landmarks(
                img,
                landmarks_list,
                None
            )
        
        return img
    
    def close(self):
        """Release resources."""
        if hasattr(self, 'pose'):
            self.pose.close()
            logger.debug("Pose estimator closed")
    
    def __del__(self):
        """Destructor."""
        self.close()


class PoseFeatureExtractor:
    """Extract features from pose landmarks for action recognition."""
    
    @staticmethod
    def extract_angles(landmarks: PoseLandmarks) -> Dict[str, float]:
        """
        Extract key joint angles.
        
        Args:
            landmarks: Pose landmarks
            
        Returns:
            Dictionary of joint angles
        """
        mp_pose = mp.solutions.pose.PoseLandmark
        
        angles = {}
        
        # Helper function to calculate angle
        def calculate_angle(p1: Tuple, p2: Tuple, p3: Tuple) -> float:
            """Calculate angle between three points."""
            v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
            v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle)
            
            return np.degrees(angle)
        
        # Left elbow angle
        left_shoulder = landmarks.get_xy(mp_pose.LEFT_SHOULDER.value)
        left_elbow = landmarks.get_xy(mp_pose.LEFT_ELBOW.value)
        left_wrist = landmarks.get_xy(mp_pose.LEFT_WRIST.value)
        angles['left_elbow'] = calculate_angle(left_shoulder, left_elbow, left_wrist)
        
        # Right elbow angle
        right_shoulder = landmarks.get_xy(mp_pose.RIGHT_SHOULDER.value)
        right_elbow = landmarks.get_xy(mp_pose.RIGHT_ELBOW.value)
        right_wrist = landmarks.get_xy(mp_pose.RIGHT_WRIST.value)
        angles['right_elbow'] = calculate_angle(right_shoulder, right_elbow, right_wrist)
        
        # Left knee angle
        left_hip = landmarks.get_xy(mp_pose.LEFT_HIP.value)
        left_knee = landmarks.get_xy(mp_pose.LEFT_KNEE.value)
        left_ankle = landmarks.get_xy(mp_pose.LEFT_ANKLE.value)
        angles['left_knee'] = calculate_angle(left_hip, left_knee, left_ankle)
        
        # Right knee angle
        right_hip = landmarks.get_xy(mp_pose.RIGHT_HIP.value)
        right_knee = landmarks.get_xy(mp_pose.RIGHT_KNEE.value)
        right_ankle = landmarks.get_xy(mp_pose.RIGHT_ANKLE.value)
        angles['right_knee'] = calculate_angle(right_hip, right_knee, right_ankle)
        
        return angles
    
    @staticmethod
    def extract_distances(landmarks: PoseLandmarks) -> Dict[str, float]:
        """
        Extract key distances between landmarks.
        
        Args:
            landmarks: Pose landmarks
            
        Returns:
            Dictionary of distances
        """
        mp_pose = mp.solutions.pose.PoseLandmark
        
        distances = {}
        
        # Hand to head distance
        left_wrist = landmarks.get_xy(mp_pose.LEFT_WRIST.value)
        nose = landmarks.get_xy(mp_pose.NOSE.value)
        distances['left_hand_to_head'] = np.linalg.norm(
            np.array(left_wrist) - np.array(nose)
        )
        
        right_wrist = landmarks.get_xy(mp_pose.RIGHT_WRIST.value)
        distances['right_hand_to_head'] = np.linalg.norm(
            np.array(right_wrist) - np.array(nose)
        )
        
        # Shoulder width
        left_shoulder = landmarks.get_xy(mp_pose.LEFT_SHOULDER.value)
        right_shoulder = landmarks.get_xy(mp_pose.RIGHT_SHOULDER.value)
        distances['shoulder_width'] = np.linalg.norm(
            np.array(left_shoulder) - np.array(right_shoulder)
        )
        
        return distances
    
    @staticmethod
    def extract_normalized_features(landmarks: PoseLandmarks) -> np.ndarray:
        """
        Extract normalized features for ML models.
        
        Args:
            landmarks: Pose landmarks
            
        Returns:
            Feature vector
        """
        # Get all x, y coordinates (ignore z and visibility)
        coords = landmarks.landmarks[:, :2].flatten()
        
        # Normalize by torso size
        mp_pose = mp.solutions.pose.PoseLandmark
        left_shoulder = landmarks.get_xy(mp_pose.LEFT_SHOULDER.value)
        right_shoulder = landmarks.get_xy(mp_pose.RIGHT_SHOULDER.value)
        left_hip = landmarks.get_xy(mp_pose.LEFT_HIP.value)
        
        torso_size = np.linalg.norm(
            np.array(left_shoulder) - np.array(left_hip)
        )
        
        if torso_size > 0:
            coords = coords / torso_size
        
        return coords


class RuleBasedActionRecognizer:
    """Simple rule-based action recognition."""
    
    def __init__(self):
        """Initialize rule-based recognizer."""
        self.mp_pose = mp.solutions.pose.PoseLandmark
    
    def recognize(self, landmarks: PoseLandmarks) -> str:
        """
        Recognize action from pose landmarks.
        
        Args:
            landmarks: Pose landmarks
            
        Returns:
            Action label
        """
        # Extract key points
        left_wrist = landmarks.get_xy(self.mp_pose.LEFT_WRIST.value)
        right_wrist = landmarks.get_xy(self.mp_pose.RIGHT_WRIST.value)
        nose = landmarks.get_xy(self.mp_pose.NOSE.value)
        left_shoulder = landmarks.get_xy(self.mp_pose.LEFT_SHOULDER.value)
        left_hip = landmarks.get_xy(self.mp_pose.LEFT_HIP.value)
        left_knee = landmarks.get_xy(self.mp_pose.LEFT_KNEE.value)
        
        # Waving detection (hands above shoulders)
        if left_wrist[1] < nose[1] and right_wrist[1] < nose[1]:
            return "Waving"
        
        # Sitting detection (knees bent significantly)
        if left_knee[1] > left_hip[1]:
            return "Sitting"
        
        # Standing
        return "Standing"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Pose utilities module loaded successfully")
    print("\nAvailable classes:")
    print("  - PoseEstimator: MediaPipe-based pose estimation")
    print("  - PoseLandmarks: Container for pose data")
    print("  - PoseFeatureExtractor: Extract features for ML")
    print("  - RuleBasedActionRecognizer: Simple action recognition")

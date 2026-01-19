"""
Computer Vision System
=====================
Production-ready face recognition, pose estimation, and action recognition.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from src.core.face_recognizer import FaceRecognizer
from src.core.action_recognizer import ActionRecognizer
from src.core.person_tracker import PersonTracker
from src.core.integrated_system import IntegratedSystem

__all__ = [
    'FaceRecognizer',
    'ActionRecognizer',
    'PersonTracker',
    'IntegratedSystem',
]

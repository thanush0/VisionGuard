"""
Pytest Configuration and Fixtures
=================================
Shared fixtures and configuration for all tests.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
import tempfile
import shutil

from src.utils.face_utils import Face


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    # Create a simple 640x480 RGB image
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    # Add some pattern
    image[100:300, 200:400] = [255, 0, 0]  # Blue rectangle
    return image


@pytest.fixture
def sample_face():
    """Create a sample Face object."""
    bbox = (100, 100, 200, 200)
    confidence = 0.95
    image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    embedding = np.random.randn(512).astype(np.float32)
    
    return Face(
        bbox=bbox,
        confidence=confidence,
        image=image,
        embedding=embedding,
        identity="Test_Person",
        identity_confidence=0.85
    )


@pytest.fixture
def sample_faces():
    """Create multiple sample Face objects."""
    faces = []
    for i in range(3):
        bbox = (100 + i*150, 100, 200 + i*150, 200)
        image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        embedding = np.random.randn(512).astype(np.float32)
        
        face = Face(
            bbox=bbox,
            confidence=0.9 - i*0.1,
            image=image,
            embedding=embedding,
            identity=f"Person_{i}",
            identity_confidence=0.8 - i*0.1
        )
        faces.append(face)
    
    return faces


@pytest.fixture
def sample_embedding():
    """Create a sample face embedding."""
    return np.random.randn(512).astype(np.float32)


@pytest.fixture
def sample_embeddings():
    """Create multiple sample embeddings."""
    return np.random.randn(10, 512).astype(np.float32)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    # Cleanup
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_config(temp_dir):
    """Create a mock configuration."""
    config = {
        'paths': {
            'dataset': temp_dir / 'dataset',
            'models': temp_dir / 'models',
            'logs': temp_dir / 'logs',
            'output': temp_dir / 'output',
            'temp': temp_dir / 'temp',
        },
        'camera': {
            'device_id': 0,
            'width': 640,
            'height': 480,
            'fps': 30,
        },
        'face_detection': {
            'min_face_size': 40,
            'confidence_threshold': 0.5,
            'max_faces': 10,
            'image_size': 160,
        },
        'face_recognition': {
            'confidence_threshold': 0.70,
            'unknown_threshold': 0.60,
            'use_gpu': False,
        }
    }
    
    # Create directories
    for path in config['paths'].values():
        path.mkdir(parents=True, exist_ok=True)
    
    return config


@pytest.fixture
def sample_video_frame():
    """Create a sample video frame."""
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return frame


@pytest.fixture
def sample_pose_landmarks():
    """Create sample pose landmarks."""
    # 33 landmarks with (x, y, z, visibility)
    landmarks = np.random.rand(33, 4).astype(np.float32)
    landmarks[:, 3] = np.random.rand(33) * 0.5 + 0.5  # Visibility 0.5-1.0
    return landmarks


@pytest.fixture(autouse=True)
def reset_logging():
    """Reset logging configuration before each test."""
    import logging
    # Clear all handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    # Reset level
    logging.root.setLevel(logging.WARNING)

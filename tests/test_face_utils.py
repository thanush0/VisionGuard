"""
Tests for Face Utilities Module
================================
"""

import pytest
import numpy as np
import cv2

from src.utils.face_utils import (
    Face, FaceQualityChecker,
    compute_face_distance, compute_face_similarity,
    draw_face_box
)


class TestFaceClass:
    """Tests for Face data class."""
    
    def test_face_initialization(self, sample_face):
        """Test Face object initialization."""
        assert sample_face.bbox == (100, 100, 200, 200)
        assert sample_face.confidence == 0.95
        assert sample_face.identity == "Test_Person"
        assert sample_face.identity_confidence == 0.85
    
    def test_face_properties(self, sample_face):
        """Test Face property methods."""
        assert sample_face.x1 == 100
        assert sample_face.y1 == 100
        assert sample_face.x2 == 200
        assert sample_face.y2 == 200
        assert sample_face.width == 100
        assert sample_face.height == 100
        assert sample_face.center == (150, 150)
        assert sample_face.area == 10000
    
    def test_face_is_valid(self, sample_face):
        """Test face validation."""
        assert sample_face.is_valid(min_size=40) is True
        assert sample_face.is_valid(min_size=150) is False
    
    def test_face_repr(self, sample_face):
        """Test Face string representation."""
        repr_str = repr(sample_face)
        assert "Face" in repr_str
        assert "Test_Person" in repr_str


class TestFaceQualityChecker:
    """Tests for face quality checking."""
    
    def test_check_blur_sharp_image(self):
        """Test blur detection on sharp image."""
        # Create sharp image with edges
        image = np.zeros((100, 100), dtype=np.uint8)
        image[40:60, 40:60] = 255
        
        is_sharp, score = FaceQualityChecker.check_blur(image, threshold=100.0)
        assert isinstance(is_sharp, bool)
        assert isinstance(score, (float, np.floating))
        assert score >= 0
    
    def test_check_blur_blurry_image(self):
        """Test blur detection on blurry image."""
        # Create blurry image
        image = np.random.randint(100, 150, (100, 100), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (15, 15), 5)
        
        is_sharp, score = FaceQualityChecker.check_blur(image, threshold=100.0)
        assert isinstance(is_sharp, bool)
        assert isinstance(score, (float, np.floating))
    
    def test_check_brightness(self):
        """Test brightness checking."""
        # Create bright image
        bright_image = np.full((100, 100), 200, dtype=np.uint8)
        is_ok, brightness = FaceQualityChecker.check_brightness(bright_image)
        assert isinstance(is_ok, bool)
        assert 150 < brightness < 250
        
        # Create dark image
        dark_image = np.full((100, 100), 20, dtype=np.uint8)
        is_ok, brightness = FaceQualityChecker.check_brightness(dark_image)
        assert isinstance(brightness, (float, np.floating))
        assert brightness < 50
    
    def test_assess_quality(self):
        """Test comprehensive quality assessment."""
        image = np.random.randint(50, 200, (100, 100), dtype=np.uint8)
        quality = FaceQualityChecker.assess_quality(image)
        
        assert 'is_sharp' in quality
        assert 'blur_score' in quality
        assert 'is_brightness_ok' in quality
        assert 'brightness' in quality
        assert 'overall_quality' in quality
        
        assert isinstance(quality['overall_quality'], bool)


class TestEmbeddingFunctions:
    """Tests for embedding utility functions."""
    
    def test_compute_face_distance(self, sample_embedding):
        """Test Euclidean distance computation."""
        emb1 = sample_embedding
        emb2 = sample_embedding + 0.1
        
        distance = compute_face_distance(emb1, emb2)
        assert isinstance(distance, (float, np.floating))
        assert distance >= 0
        
        # Same embedding should have zero distance
        zero_distance = compute_face_distance(emb1, emb1)
        assert zero_distance < 1e-6
    
    def test_compute_face_similarity(self, sample_embedding):
        """Test cosine similarity computation."""
        emb1 = sample_embedding
        emb2 = sample_embedding.copy()
        
        similarity = compute_face_similarity(emb1, emb2)
        assert isinstance(similarity, (float, np.floating))
        assert -1 <= similarity <= 1
        
        # Same embedding should have similarity close to 1
        assert similarity > 0.99
        
        # Opposite embedding
        emb3 = -emb1
        similarity_opposite = compute_face_similarity(emb1, emb3)
        assert similarity_opposite < 0


class TestVisualization:
    """Tests for visualization functions."""
    
    def test_draw_face_box(self, sample_image, sample_face):
        """Test drawing face bounding box."""
        result = draw_face_box(sample_image, sample_face)
        
        assert result.shape == sample_image.shape
        assert not np.array_equal(result, sample_image)  # Image should be modified
    
    def test_draw_face_box_no_label(self, sample_image, sample_face):
        """Test drawing face box without label."""
        result = draw_face_box(sample_image, sample_face, show_label=False)
        
        assert result.shape == sample_image.shape
    
    def test_draw_face_box_custom_color(self, sample_image, sample_face):
        """Test drawing with custom color."""
        red_color = (0, 0, 255)
        result = draw_face_box(sample_image, sample_face, color=red_color)
        
        assert result.shape == sample_image.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

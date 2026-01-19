"""
Tests for Model Utilities Module
=================================
"""

import pytest
import numpy as np
import joblib
from pathlib import Path

from src.utils.model_utils import (
    save_sklearn_model, load_sklearn_model,
    get_device, check_model_exists,
    normalize_embeddings, compute_embedding_distances,
    ModelCache
)


class TestModelSaveLoad:
    """Tests for model saving and loading."""
    
    def test_save_load_sklearn_model(self, temp_dir):
        """Test saving and loading scikit-learn model."""
        from sklearn.svm import SVC
        
        # Create and train simple model
        X = np.random.randn(10, 5)
        y = np.random.randint(0, 2, 10)
        model = SVC()
        model.fit(X, y)
        
        # Save model
        model_path = temp_dir / "test_model.pkl"
        save_sklearn_model(model, model_path, "test model")
        
        assert model_path.exists()
        
        # Load model
        loaded_model = load_sklearn_model(model_path, "test model")
        
        # Test loaded model works
        predictions = loaded_model.predict(X)
        assert predictions.shape == y.shape
    
    def test_load_nonexistent_model(self, temp_dir):
        """Test loading non-existent model raises error."""
        from src.utils.model_utils import ModelLoadError
        
        model_path = temp_dir / "nonexistent.pkl"
        
        with pytest.raises(ModelLoadError):
            load_sklearn_model(model_path)
    
    def test_save_model_with_metadata(self, temp_dir):
        """Test saving model with metadata."""
        from sklearn.svm import SVC
        
        model = SVC()
        model.fit(np.random.randn(10, 5), np.random.randint(0, 2, 10))
        
        model_path = temp_dir / "model_with_meta.pkl"
        metadata = {
            'accuracy': 0.95,
            'training_date': '2024-01-01',
            'num_classes': 2
        }
        
        save_sklearn_model(model, model_path, "test", metadata=metadata)
        
        assert model_path.exists()
        assert (temp_dir / "model_with_meta.json").exists()


class TestDeviceSelection:
    """Tests for device selection."""
    
    def test_get_device_cpu(self):
        """Test getting CPU device."""
        device = get_device(use_gpu=False)
        assert device == 'cpu'
    
    def test_get_device_auto(self):
        """Test automatic device selection."""
        device = get_device(use_gpu=True)
        assert device in ['cpu', 'cuda:0']


class TestModelInfo:
    """Tests for model information functions."""
    
    def test_check_model_exists(self, temp_dir):
        """Test checking if model exists."""
        model_path = temp_dir / "test.pkl"
        
        # Should not exist initially
        assert not check_model_exists(model_path)
        
        # Create file
        model_path.touch()
        
        # Should exist now
        assert check_model_exists(model_path)


class TestEmbeddingOperations:
    """Tests for embedding operations."""
    
    def test_normalize_embeddings(self, sample_embeddings):
        """Test L2 normalization of embeddings."""
        normalized = normalize_embeddings(sample_embeddings)
        
        # Check shape preserved
        assert normalized.shape == sample_embeddings.shape
        
        # Check L2 norm is 1 (or very close)
        norms = np.linalg.norm(normalized, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-6)
    
    def test_compute_embedding_distances_euclidean(self, sample_embedding, sample_embeddings):
        """Test Euclidean distance computation."""
        distances = compute_embedding_distances(
            sample_embedding,
            sample_embeddings,
            metric='euclidean'
        )
        
        assert distances.shape == (len(sample_embeddings),)
        assert np.all(distances >= 0)
    
    def test_compute_embedding_distances_cosine(self, sample_embedding, sample_embeddings):
        """Test cosine distance computation."""
        distances = compute_embedding_distances(
            sample_embedding,
            sample_embeddings,
            metric='cosine'
        )
        
        assert distances.shape == (len(sample_embeddings),)
        # Cosine distance should be in [0, 2]
        assert np.all(distances >= 0)
        assert np.all(distances <= 2)
    
    def test_compute_embedding_distances_invalid_metric(self, sample_embedding, sample_embeddings):
        """Test invalid metric raises error."""
        with pytest.raises(ValueError):
            compute_embedding_distances(
                sample_embedding,
                sample_embeddings,
                metric='invalid'
            )


class TestModelCache:
    """Tests for model caching."""
    
    def test_cache_operations(self):
        """Test cache get/set operations."""
        cache = ModelCache()
        
        # Initially empty
        assert cache.get('test_key') is None
        assert not cache.has('test_key')
        
        # Add item
        test_model = {'data': 'test'}
        cache.set('test_key', test_model)
        
        # Should exist now
        assert cache.has('test_key')
        assert cache.get('test_key') == test_model
    
    def test_cache_clear(self):
        """Test cache clearing."""
        cache = ModelCache()
        
        cache.set('key1', 'value1')
        cache.set('key2', 'value2')
        
        assert cache.has('key1')
        assert cache.has('key2')
        
        cache.clear()
        
        assert not cache.has('key1')
        assert not cache.has('key2')
    
    def test_cache_remove(self):
        """Test removing specific item from cache."""
        cache = ModelCache()
        
        cache.set('key1', 'value1')
        cache.set('key2', 'value2')
        
        cache.remove('key1')
        
        assert not cache.has('key1')
        assert cache.has('key2')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

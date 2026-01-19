"""
Model Utilities Module
=====================
Functions for loading, saving, and managing ML models.
Handles model versioning, caching, and error recovery.
"""

import joblib
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Custom exception for model loading errors."""
    pass


class ModelSaveError(Exception):
    """Custom exception for model saving errors."""
    pass


def load_sklearn_model(model_path: Path, model_name: str = "model") -> Any:
    """
    Load scikit-learn model with error handling.
    
    Args:
        model_path: Path to model file
        model_name: Model name for logging
        
    Returns:
        Loaded model
        
    Raises:
        ModelLoadError: If loading fails
    """
    try:
        if not model_path.exists():
            raise ModelLoadError(f"{model_name} file not found: {model_path}")
        
        logger.info(f"Loading {model_name} from: {model_path}")
        model = joblib.load(model_path)
        logger.info(f"{model_name} loaded successfully")
        
        return model
        
    except Exception as e:
        logger.error(f"Failed to load {model_name}: {e}")
        raise ModelLoadError(f"Cannot load {model_name} from {model_path}: {e}")


def save_sklearn_model(
    model: Any,
    model_path: Path,
    model_name: str = "model",
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Save scikit-learn model with metadata.
    
    Args:
        model: Model to save
        model_path: Path to save model
        model_name: Model name for logging
        metadata: Optional metadata to save alongside model
        
    Raises:
        ModelSaveError: If saving fails
    """
    try:
        # Create directory if needed
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving {model_name} to: {model_path}")
        joblib.dump(model, model_path)
        logger.info(f"{model_name} saved successfully")
        
        # Save metadata if provided
        if metadata:
            metadata_path = model_path.with_suffix('.json')
            save_model_metadata(metadata_path, metadata)
        
    except Exception as e:
        logger.error(f"Failed to save {model_name}: {e}")
        raise ModelSaveError(f"Cannot save {model_name} to {model_path}: {e}")


def load_pytorch_model(
    model: torch.nn.Module,
    model_path: Path,
    device: Optional[str] = None,
    model_name: str = "model"
) -> torch.nn.Module:
    """
    Load PyTorch model weights.
    
    Args:
        model: Model instance to load weights into
        model_path: Path to model weights file
        device: Device to load model on
        model_name: Model name for logging
        
    Returns:
        Model with loaded weights
        
    Raises:
        ModelLoadError: If loading fails
    """
    try:
        if not model_path.exists():
            raise ModelLoadError(f"{model_name} file not found: {model_path}")
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        logger.info(f"Loading {model_name} from: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(device)
        model.eval()
        
        logger.info(f"{model_name} loaded successfully on {device}")
        
        return model
        
    except Exception as e:
        logger.error(f"Failed to load {model_name}: {e}")
        raise ModelLoadError(f"Cannot load {model_name} from {model_path}: {e}")


def save_pytorch_model(
    model: torch.nn.Module,
    model_path: Path,
    model_name: str = "model",
    epoch: Optional[int] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    metrics: Optional[Dict[str, float]] = None
) -> None:
    """
    Save PyTorch model with training state.
    
    Args:
        model: Model to save
        model_path: Path to save model
        model_name: Model name for logging
        epoch: Current epoch number
        optimizer: Optimizer state (optional)
        metrics: Training metrics (optional)
        
    Raises:
        ModelSaveError: If saving fails
    """
    try:
        # Create directory if needed
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving {model_name} to: {model_path}")
        
        # Prepare checkpoint
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'timestamp': datetime.now().isoformat(),
        }
        
        if epoch is not None:
            checkpoint['epoch'] = epoch
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if metrics is not None:
            checkpoint['metrics'] = metrics
        
        # Save checkpoint
        torch.save(checkpoint, model_path)
        logger.info(f"{model_name} saved successfully")
        
    except Exception as e:
        logger.error(f"Failed to save {model_name}: {e}")
        raise ModelSaveError(f"Cannot save {model_name} to {model_path}: {e}")


def save_model_metadata(metadata_path: Path, metadata: Dict[str, Any]) -> None:
    """
    Save model metadata to JSON file.
    
    Args:
        metadata_path: Path to metadata file
        metadata: Metadata dictionary
    """
    try:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Add timestamp if not present
        if 'timestamp' not in metadata:
            metadata['timestamp'] = datetime.now().isoformat()
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.debug(f"Metadata saved to: {metadata_path}")
        
    except Exception as e:
        logger.warning(f"Failed to save metadata: {e}")


def load_model_metadata(metadata_path: Path) -> Optional[Dict[str, Any]]:
    """
    Load model metadata from JSON file.
    
    Args:
        metadata_path: Path to metadata file
        
    Returns:
        Metadata dictionary or None if not found
    """
    try:
        if not metadata_path.exists():
            return None
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        return metadata
        
    except Exception as e:
        logger.warning(f"Failed to load metadata: {e}")
        return None


def get_device(use_gpu: bool = True, gpu_id: int = 0) -> str:
    """
    Get appropriate device for computation.
    
    Args:
        use_gpu: Whether to use GPU if available
        gpu_id: GPU device ID
        
    Returns:
        Device string ('cuda:0', 'cpu', etc.)
    """
    if use_gpu and torch.cuda.is_available():
        device = f'cuda:{gpu_id}'
        logger.info(f"Using GPU: {torch.cuda.get_device_name(gpu_id)}")
    else:
        device = 'cpu'
        logger.info("Using CPU")
    
    return device


def check_model_exists(model_path: Path) -> bool:
    """
    Check if model file exists.
    
    Args:
        model_path: Path to model file
        
    Returns:
        True if model exists
    """
    return model_path.exists() and model_path.is_file()


def get_model_info(model_path: Path) -> Dict[str, Any]:
    """
    Get information about a saved model.
    
    Args:
        model_path: Path to model file
        
    Returns:
        Dictionary with model information
    """
    info = {
        'path': str(model_path),
        'exists': model_path.exists(),
        'size_mb': None,
        'modified': None,
        'metadata': None
    }
    
    if model_path.exists():
        # Get file size
        size_bytes = model_path.stat().st_size
        info['size_mb'] = size_bytes / (1024 * 1024)
        
        # Get modification time
        mtime = model_path.stat().st_mtime
        info['modified'] = datetime.fromtimestamp(mtime).isoformat()
        
        # Try to load metadata
        metadata_path = model_path.with_suffix('.json')
        info['metadata'] = load_model_metadata(metadata_path)
    
    return info


class ModelCache:
    """Cache for loaded models to avoid repeated loading."""
    
    def __init__(self):
        self._cache: Dict[str, Any] = {}
    
    def get(self, key: str) -> Optional[Any]:
        """Get model from cache."""
        return self._cache.get(key)
    
    def set(self, key: str, model: Any) -> None:
        """Store model in cache."""
        self._cache[key] = model
        logger.debug(f"Model cached: {key}")
    
    def has(self, key: str) -> bool:
        """Check if model is in cache."""
        return key in self._cache
    
    def clear(self) -> None:
        """Clear all cached models."""
        self._cache.clear()
        logger.debug("Model cache cleared")
    
    def remove(self, key: str) -> None:
        """Remove specific model from cache."""
        if key in self._cache:
            del self._cache[key]
            logger.debug(f"Removed from cache: {key}")


# Global model cache instance
_model_cache = ModelCache()


def get_model_cache() -> ModelCache:
    """Get global model cache instance."""
    return _model_cache


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    L2-normalize embeddings.
    
    Args:
        embeddings: Embedding vectors (N x D)
        
    Returns:
        Normalized embeddings
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)  # Avoid division by zero
    return embeddings / norms


def compute_embedding_distances(
    query_embedding: np.ndarray,
    database_embeddings: np.ndarray,
    metric: str = 'euclidean'
) -> np.ndarray:
    """
    Compute distances between query and database embeddings.
    
    Args:
        query_embedding: Query embedding (D,)
        database_embeddings: Database embeddings (N x D)
        metric: Distance metric ('euclidean' or 'cosine')
        
    Returns:
        Array of distances (N,)
    """
    if metric == 'euclidean':
        distances = np.linalg.norm(
            database_embeddings - query_embedding,
            axis=1
        )
    elif metric == 'cosine':
        # Cosine distance = 1 - cosine similarity
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        db_norms = database_embeddings / np.linalg.norm(
            database_embeddings, axis=1, keepdims=True
        )
        similarities = np.dot(db_norms, query_norm)
        distances = 1 - similarities
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return distances


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Model utilities module loaded successfully")
    print("\nAvailable functions:")
    print("  - load_sklearn_model() / save_sklearn_model()")
    print("  - load_pytorch_model() / save_pytorch_model()")
    print("  - get_device()")
    print("  - ModelCache class for caching loaded models")

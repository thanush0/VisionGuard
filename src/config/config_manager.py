"""
Configuration Manager Module
============================
Handles loading and accessing configuration from config.yaml and environment variables.
Provides centralized, type-safe access to all configuration parameters.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


class ConfigurationError(Exception):
    """Custom exception for configuration-related errors."""
    pass


@dataclass
class PathConfig:
    """Configuration for paths."""
    dataset: Path
    models: Path
    logs: Path
    output: Path
    temp: Path
    yolo_model: Path
    facenet_weights: str
    face_classifier: Path
    label_encoder: Path
    action_model: Path
    enhancement_models: Path


@dataclass
class CameraConfig:
    """Configuration for camera settings."""
    device_id: int
    video_file: Optional[str]
    width: int
    height: int
    fps: int
    buffer_size: int
    skip_frames: int
    display_fps: bool


@dataclass
class FaceDetectionConfig:
    """Configuration for face detection."""
    min_face_size: int
    confidence_threshold: float
    max_faces: int
    image_size: int


@dataclass
class FaceRecognitionConfig:
    """Configuration for face recognition."""
    confidence_threshold: float
    unknown_threshold: float
    max_distance: float
    use_gpu: bool


@dataclass
class ActionRecognitionConfig:
    """Configuration for action recognition."""
    enabled: bool
    mode: str
    sequence_length: int
    confidence_threshold: float
    classes: list
    lstm: Dict[str, Any]


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str
    console_output: bool
    file_output: bool
    log_file: str
    max_bytes: int
    backup_count: int
    format: str
    date_format: str


class ConfigManager:
    """
    Singleton class to manage application configuration.
    
    Usage:
        config = ConfigManager.get_instance()
        dataset_path = config.paths.dataset
        camera_id = config.camera.device_id
    """
    
    _instance: Optional['ConfigManager'] = None
    _config: Dict[str, Any] = {}
    _root_dir: Path = None
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to config.yaml file. If None, searches for it.
        """
        if ConfigManager._instance is not None:
            raise ConfigurationError("ConfigManager is a singleton. Use get_instance().")
        
        self._root_dir = self._find_project_root()
        self._load_config(config_path)
        self._load_env_variables()
        self._resolve_paths()
        self._validate_config()
        
        ConfigManager._instance = self
    
    @classmethod
    def get_instance(cls, config_path: Optional[str] = None) -> 'ConfigManager':
        """
        Get singleton instance of ConfigManager.
        
        Args:
            config_path: Path to config file (only used on first call)
            
        Returns:
            ConfigManager instance
        """
        if cls._instance is None:
            cls._instance = cls(config_path)
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        """Reset singleton instance (useful for testing)."""
        cls._instance = None
    
    def _find_project_root(self) -> Path:
        """
        Find project root directory.
        
        Returns:
            Path to project root
        """
        # Start from current file and go up
        current = Path(__file__).resolve()
        
        # Go up until we find config directory or reach root
        for parent in [current] + list(current.parents):
            if (parent / 'config').exists() or (parent / 'config.yaml').exists():
                return parent
        
        # If not found, use current working directory
        return Path.cwd()
    
    def _load_config(self, config_path: Optional[str] = None):
        """
        Load configuration from YAML file.
        
        Args:
            config_path: Path to config file
            
        Raises:
            ConfigurationError: If config file not found or invalid
        """
        if config_path is None:
            # Search for config file
            possible_paths = [
                self._root_dir / 'config' / 'config.yaml',
                self._root_dir / 'config.yaml',
                Path('config/config.yaml'),
                Path('config.yaml'),
            ]
            
            for path in possible_paths:
                if path.exists():
                    config_path = path
                    break
            
            if config_path is None:
                raise ConfigurationError(
                    f"Config file not found. Searched in: {[str(p) for p in possible_paths]}"
                )
        
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise ConfigurationError(f"Config file not found: {config_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from: {config_path}")
        except yaml.YAMLError as e:
            raise ConfigurationError(f"Invalid YAML in config file: {e}")
        except Exception as e:
            raise ConfigurationError(f"Error loading config file: {e}")
    
    def _load_env_variables(self):
        """Load and override configuration from environment variables."""
        # Override with environment variables
        if 'PROJECT_ROOT' in os.environ:
            self._root_dir = Path(os.environ['PROJECT_ROOT'])
        
        if 'LOG_LEVEL' in os.environ:
            self._config['logging']['level'] = os.environ['LOG_LEVEL']
        
        if 'USE_GPU' in os.environ:
            use_gpu = os.environ['USE_GPU'].lower() in ('true', '1', 'yes')
            self._config['face_recognition']['use_gpu'] = use_gpu
            self._config['performance']['use_gpu'] = use_gpu
        
        if 'DEBUG_MODE' in os.environ:
            debug = os.environ['DEBUG_MODE'].lower() in ('true', '1', 'yes')
            self._config['development']['debug_mode'] = debug
    
    def _resolve_paths(self):
        """Resolve all relative paths to absolute paths."""
        paths = self._config.get('paths', {})
        
        for key, value in paths.items():
            if isinstance(value, str) and not key.endswith('_weights'):
                # Convert to absolute path relative to project root
                abs_path = self._root_dir / value
                paths[key] = abs_path
        
        self._config['paths'] = paths
    
    def _validate_config(self):
        """Validate configuration parameters."""
        required_sections = ['paths', 'camera', 'face_detection', 'face_recognition', 'logging']
        
        for section in required_sections:
            if section not in self._config:
                raise ConfigurationError(f"Missing required config section: {section}")
        
        # Validate camera device ID
        camera_id = self._config['camera']['device_id']
        if not isinstance(camera_id, int) or camera_id < -1:
            raise ConfigurationError(f"Invalid camera device_id: {camera_id}")
        
        # Validate thresholds
        face_conf = self._config['face_recognition']['confidence_threshold']
        if not 0 <= face_conf <= 1:
            raise ConfigurationError(f"Invalid confidence_threshold: {face_conf}")
    
    @property
    def root_dir(self) -> Path:
        """Get project root directory."""
        return self._root_dir
    
    @property
    def paths(self) -> PathConfig:
        """Get path configuration."""
        p = self._config['paths']
        return PathConfig(
            dataset=Path(p['dataset']),
            models=Path(p['models']),
            logs=Path(p['logs']),
            output=Path(p['output']),
            temp=Path(p['temp']),
            yolo_model=Path(p['yolo_model']),
            facenet_weights=p['facenet_weights'],
            face_classifier=Path(p['face_classifier']),
            label_encoder=Path(p['label_encoder']),
            action_model=Path(p['action_model']),
            enhancement_models=Path(p['enhancement_models'])
        )
    
    @property
    def camera(self) -> CameraConfig:
        """Get camera configuration."""
        c = self._config['camera']
        return CameraConfig(**c)
    
    @property
    def face_detection(self) -> FaceDetectionConfig:
        """Get face detection configuration."""
        fd = self._config['face_detection']
        return FaceDetectionConfig(**fd)
    
    @property
    def face_recognition(self) -> FaceRecognitionConfig:
        """Get face recognition configuration."""
        fr = self._config['face_recognition']
        return FaceRecognitionConfig(**fr)
    
    @property
    def action_recognition(self) -> ActionRecognitionConfig:
        """Get action recognition configuration."""
        ar = self._config['action_recognition']
        return ActionRecognitionConfig(**ar)
    
    @property
    def logging_config(self) -> LoggingConfig:
        """Get logging configuration."""
        lc = self._config['logging']
        return LoggingConfig(**lc)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-notation key.
        
        Args:
            key: Configuration key (e.g., 'camera.device_id')
            default: Default value if key not found
            
        Returns:
            Configuration value
            
        Example:
            >>> config.get('camera.device_id')
            0
            >>> config.get('nonexistent.key', 'default')
            'default'
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """
        Set configuration value by dot-notation key.
        
        Args:
            key: Configuration key (e.g., 'camera.device_id')
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def create_directories(self):
        """Create all necessary directories if they don't exist."""
        directories = [
            self.paths.dataset,
            self.paths.models,
            self.paths.logs,
            self.paths.output,
            self.paths.temp,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")
    
    def __repr__(self) -> str:
        return f"ConfigManager(root={self._root_dir})"


# Convenience function for quick access
def get_config(config_path: Optional[str] = None) -> ConfigManager:
    """
    Get configuration manager instance.
    
    Args:
        config_path: Path to config file (optional)
        
    Returns:
        ConfigManager instance
    """
    return ConfigManager.get_instance(config_path)


if __name__ == "__main__":
    # Test configuration loading
    logging.basicConfig(level=logging.DEBUG)
    
    try:
        config = get_config()
        print(f"Configuration loaded successfully!")
        print(f"Root directory: {config.root_dir}")
        print(f"Dataset path: {config.paths.dataset}")
        print(f"Camera ID: {config.camera.device_id}")
        print(f"Face confidence: {config.face_recognition.confidence_threshold}")
    except ConfigurationError as e:
        print(f"Configuration error: {e}")

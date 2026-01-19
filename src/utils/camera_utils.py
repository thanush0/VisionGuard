"""
Camera Utilities Module
=======================
Handles camera initialization, frame capture, and video processing.
Provides robust error handling and fallback mechanisms.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Generator
from pathlib import Path
import logging
import time

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Custom exception for camera-related errors."""
    pass


class Camera:
    """
    Camera handler with robust error handling and fallback options.
    
    Supports webcam, video files, and image sequences.
    """
    
    def __init__(
        self,
        device_id: int = 0,
        video_file: Optional[str] = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        buffer_size: int = 1
    ):
        """
        Initialize camera.
        
        Args:
            device_id: Camera device ID (0 for default, -1 for video file)
            video_file: Path to video file (if device_id is -1)
            width: Desired frame width
            height: Desired frame height
            fps: Desired frames per second
            buffer_size: Camera buffer size
            
        Raises:
            CameraError: If camera cannot be initialized
        """
        self.device_id = device_id
        self.video_file = video_file
        self.width = width
        self.height = height
        self.fps = fps
        self.buffer_size = buffer_size
        self.cap = None
        self.is_opened = False
        self.frame_count = 0
        self.start_time = None
        
        self._initialize()
    
    def _initialize(self):
        """Initialize camera/video capture."""
        try:
            if self.device_id == -1 and self.video_file:
                # Video file mode
                if not Path(self.video_file).exists():
                    raise CameraError(f"Video file not found: {self.video_file}")
                
                logger.info(f"Opening video file: {self.video_file}")
                self.cap = cv2.VideoCapture(self.video_file)
            else:
                # Webcam mode
                logger.info(f"Opening camera device: {self.device_id}")
                self.cap = cv2.VideoCapture(self.device_id)
                
                # Set camera properties
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.cap.set(cv2.CAP_PROP_FPS, self.fps)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
            
            # Check if camera opened successfully
            if not self.cap.isOpened():
                raise CameraError("Failed to open camera/video")
            
            self.is_opened = True
            self.start_time = time.time()
            
            # Get actual properties
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            
            logger.info(f"Camera opened: {actual_width}x{actual_height} @ {actual_fps}fps")
            
        except Exception as e:
            logger.error(f"Camera initialization failed: {e}")
            raise CameraError(f"Cannot initialize camera: {e}")
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from camera.
        
        Returns:
            (success, frame) tuple
        """
        if not self.is_opened:
            logger.warning("Camera not opened")
            return False, None
        
        try:
            ret, frame = self.cap.read()
            
            if ret:
                self.frame_count += 1
            
            return ret, frame
            
        except Exception as e:
            logger.error(f"Error reading frame: {e}")
            return False, None
    
    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read a frame and return only the frame (None if failed).
        
        Returns:
            Frame or None
        """
        ret, frame = self.read()
        return frame if ret else None
    
    def stream(self) -> Generator[np.ndarray, None, None]:
        """
        Generate frames from camera stream.
        
        Yields:
            Video frames
        """
        while self.is_opened:
            ret, frame = self.read()
            
            if not ret:
                break
            
            yield frame
    
    def get_fps(self) -> float:
        """
        Calculate actual FPS based on frames processed.
        
        Returns:
            Frames per second
        """
        if self.start_time is None or self.frame_count == 0:
            return 0.0
        
        elapsed = time.time() - self.start_time
        return self.frame_count / elapsed if elapsed > 0 else 0.0
    
    def release(self):
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            self.is_opened = False
            logger.info("Camera released")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
    
    def __del__(self):
        """Destructor."""
        self.release()


class FPSCounter:
    """Calculate and display FPS."""
    
    def __init__(self, window_size: int = 30):
        """
        Initialize FPS counter.
        
        Args:
            window_size: Number of frames to average over
        """
        self.window_size = window_size
        self.frame_times = []
        self.fps = 0.0
    
    def update(self):
        """Update FPS calculation with new frame."""
        current_time = time.time()
        self.frame_times.append(current_time)
        
        # Keep only recent frames
        if len(self.frame_times) > self.window_size:
            self.frame_times.pop(0)
        
        # Calculate FPS
        if len(self.frame_times) >= 2:
            elapsed = self.frame_times[-1] - self.frame_times[0]
            self.fps = (len(self.frame_times) - 1) / elapsed if elapsed > 0 else 0.0
    
    def get_fps(self) -> float:
        """Get current FPS."""
        return self.fps
    
    def draw_fps(
        self,
        frame: np.ndarray,
        position: Tuple[int, int] = (10, 30),
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """
        Draw FPS on frame.
        
        Args:
            frame: Input frame
            position: Text position (x, y)
            color: Text color (BGR)
            
        Returns:
            Frame with FPS text
        """
        fps_text = f"FPS: {self.fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )
        return frame


def resize_frame(
    frame: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    keep_aspect_ratio: bool = True
) -> np.ndarray:
    """
    Resize frame to specified dimensions.
    
    Args:
        frame: Input frame
        width: Target width (None to calculate from height)
        height: Target height (None to calculate from width)
        keep_aspect_ratio: Whether to maintain aspect ratio
        
    Returns:
        Resized frame
    """
    if width is None and height is None:
        return frame
    
    h, w = frame.shape[:2]
    
    if keep_aspect_ratio:
        if width is not None:
            height = int(h * (width / w))
        elif height is not None:
            width = int(w * (height / h))
    else:
        if width is None:
            width = w
        if height is None:
            height = h
    
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def flip_frame(frame: np.ndarray, mode: str = 'horizontal') -> np.ndarray:
    """
    Flip frame.
    
    Args:
        frame: Input frame
        mode: 'horizontal', 'vertical', or 'both'
        
    Returns:
        Flipped frame
    """
    if mode == 'horizontal':
        return cv2.flip(frame, 1)
    elif mode == 'vertical':
        return cv2.flip(frame, 0)
    elif mode == 'both':
        return cv2.flip(frame, -1)
    else:
        return frame


def check_camera_available(device_id: int = 0) -> bool:
    """
    Check if camera is available.
    
    Args:
        device_id: Camera device ID
        
    Returns:
        True if camera is available
    """
    try:
        cap = cv2.VideoCapture(device_id)
        is_available = cap.isOpened()
        cap.release()
        return is_available
    except:
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test camera availability
    if check_camera_available(0):
        print("Camera is available")
        
        # Test camera capture
        with Camera(device_id=0) as cam:
            fps_counter = FPSCounter()
            
            for i, frame in enumerate(cam.stream()):
                fps_counter.update()
                frame = fps_counter.draw_fps(frame)
                
                cv2.imshow("Camera Test", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q') or i > 100:
                    break
            
            cv2.destroyAllWindows()
    else:
        print("Camera not available")

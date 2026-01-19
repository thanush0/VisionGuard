"""
Integrated Computer Vision System
==================================
Complete system integrating face recognition, pose estimation, action recognition,
and multi-person tracking.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, List
import time
import logging

from src.config.config_manager import ConfigManager
from src.utils.logger import setup_logging
from src.utils.camera_utils import Camera, FPSCounter
from src.core.face_recognizer import FaceRecognizer
from src.core.action_recognizer import ActionRecognizer
from src.core.person_tracker import PersonTracker, Person
from src.utils.pose_utils import PoseEstimator

logger = logging.getLogger(__name__)


class IntegratedSystemError(Exception):
    """Custom exception for system errors."""
    pass


class IntegratedSystem:
    """
    Complete CV system with all features integrated.
    
    Features:
        - Multi-person face recognition
        - Pose estimation
        - Action recognition
        - Person tracking across frames
        - Real-time visualization
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize integrated system.
        
        Args:
            config_path: Path to configuration file
            
        Raises:
            IntegratedSystemError: If initialization fails
        """
        try:
            # Load configuration
            logger.info("Loading configuration...")
            self.config = ConfigManager.get_instance(config_path)
            self.config.create_directories()
            
            # Setup logging
            log_config = self.config.logging_config
            setup_logging(
                level=log_config.level,
                log_file=str(self.config.root_dir / log_config.log_file),
                console_output=log_config.console_output,
                file_output=log_config.file_output
            )
            
            logger.info("=" * 60)
            logger.info("Integrated Computer Vision System")
            logger.info("=" * 60)
            
            # Initialize components
            self._initialize_components()
            
            # Performance metrics
            self.fps_counter = FPSCounter()
            self.frame_count = 0
            self.start_time = time.time()
            
            logger.info("System initialized successfully")
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            raise IntegratedSystemError(f"Cannot initialize system: {e}")
    
    def _initialize_components(self):
        """Initialize all system components."""
        # Face recognition
        logger.info("Initializing face recognition...")
        self.face_recognizer = FaceRecognizer(
            yolo_model_path=self.config.paths.yolo_model,
            face_classifier_path=self.config.paths.face_classifier,
            label_encoder_path=self.config.paths.label_encoder,
            facenet_weights=self.config.paths.facenet_weights,
            confidence_threshold=self.config.face_recognition.confidence_threshold,
            unknown_threshold=self.config.face_recognition.unknown_threshold,
            use_gpu=self.config.face_recognition.use_gpu,
            min_face_size=self.config.face_detection.min_face_size,
            image_size=self.config.face_detection.image_size
        )
        
        # Pose estimation
        if self.config.get('pose_estimation.enabled', True):
            logger.info("Initializing pose estimation...")
            pose_config = self.config.get('pose_estimation', {})
            self.pose_estimator = PoseEstimator(
                min_detection_confidence=pose_config.get('min_detection_confidence', 0.5),
                min_tracking_confidence=pose_config.get('min_tracking_confidence', 0.5),
                model_complexity=pose_config.get('model_complexity', 1),
                smooth_landmarks=pose_config.get('smooth_landmarks', True),
                enable_segmentation=pose_config.get('enable_segmentation', False)
            )
        else:
            self.pose_estimator = None
        
        # Action recognition
        if self.config.get('action_recognition.enabled', True):
            logger.info("Initializing action recognition...")
            action_config = self.config.action_recognition
            self.action_recognizer = ActionRecognizer(
                model_path=self.config.paths.action_model if self.config.paths.action_model.exists() else None,
                action_classes=action_config.classes,
                sequence_length=action_config.sequence_length,
                confidence_threshold=action_config.confidence_threshold,
                mode=action_config.mode
            )
        else:
            self.action_recognizer = None
        
        # Person tracker
        if self.config.get('tracking.enabled', True):
            logger.info("Initializing person tracker...")
            tracking_config = self.config.get('tracking', {})
            self.person_tracker = PersonTracker(
                max_age=tracking_config.get('max_age', 30),
                min_hits=tracking_config.get('min_hits', 3),
                iou_threshold=tracking_config.get('iou_threshold', 0.3)
            )
        else:
            self.person_tracker = None
    
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame through the complete pipeline.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            (processed_frame, persons_list)
        """
        self.frame_count += 1
        
        # Detect and recognize faces
        faces = self.face_recognizer.process_frame(
            frame,
            max_faces=self.config.face_detection.max_faces
        )
        
        # Estimate poses
        poses = []
        if self.pose_estimator:
            # For now, estimate pose on full frame
            # In production, you'd estimate pose per detected person region
            pose_landmarks = self.pose_estimator.estimate_pose(frame, timestamp=time.time())
            if pose_landmarks:
                poses.append(pose_landmarks)
        
        # Track persons
        persons = []
        if self.person_tracker:
            persons = self.person_tracker.update(faces, poses)
            
            # Update action recognition for each person
            if self.action_recognizer:
                for person in persons:
                    if person.pose:
                        # Add pose to sequence
                        self.action_recognizer.add_pose(person.person_id, person.pose)
                        
                        # Recognize action if enough frames
                        if self.action_recognizer.get_sequence_length(person.person_id) >= \
                           self.action_recognizer.sequence_length:
                            action, confidence = self.action_recognizer.recognize(person.person_id)
                            person.action = action
                            person.action_confidence = confidence
        else:
            # No tracking - create temporary person objects
            from src.core.person_tracker import Person
            for i, face in enumerate(faces):
                person = Person(person_id=i, face=face)
                if i < len(poses):
                    person.pose = poses[i]
                persons.append(person)
        
        # Visualize results
        result_frame = self.visualize_results(frame, persons)
        
        # Update FPS
        self.fps_counter.update()
        
        return result_frame, persons
    
    def visualize_results(self, frame: np.ndarray, persons: List[Person]) -> np.ndarray:
        """
        Visualize detection and recognition results.
        
        Args:
            frame: Input frame
            persons: List of tracked persons
            
        Returns:
            Frame with visualizations
        """
        result = frame.copy()
        
        for person in persons:
            # Draw face box
            if person.face:
                color = (0, 255, 0) if person.identity != "Unknown" else (0, 165, 255)
                
                # Draw bounding box
                x1, y1, x2, y2 = person.bbox
                cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = person.get_status_text()
                label_y = y1 - 10 if y1 > 30 else y1 + 20
                
                # Background for text
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(result, (x1, label_y - text_h - 5), (x1 + text_w, label_y + 5), color, -1)
                cv2.putText(result, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Draw pose skeleton
            if person.pose and self.pose_estimator:
                result = self.pose_estimator.draw_landmarks(result, person.pose)
        
        # Draw FPS
        if self.config.camera.display_fps:
            result = self.fps_counter.draw_fps(result)
        
        # Draw system info
        info_text = f"Persons: {len(persons)}"
        cv2.putText(result, info_text, (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        return result
    
    def run_camera(self):
        """Run system with camera input."""
        logger.info("Starting camera mode...")
        
        try:
            # Initialize camera
            camera = Camera(
                device_id=self.config.camera.device_id,
                video_file=self.config.camera.video_file,
                width=self.config.camera.width,
                height=self.config.camera.height,
                fps=self.config.camera.fps
            )
            
            logger.info("Press 'q' to quit, 's' to save frame")
            
            with camera:
                for frame in camera.stream():
                    # Process frame
                    result_frame, persons = self.process_frame(frame)
                    
                    # Display
                    cv2.imshow("Integrated CV System", result_frame)
                    
                    # Handle keyboard input
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        logger.info("Quit requested")
                        break
                    elif key == ord('s'):
                        # Save frame
                        output_path = self.config.paths.output / f"frame_{self.frame_count}.jpg"
                        cv2.imwrite(str(output_path), result_frame)
                        logger.info(f"Frame saved: {output_path}")
            
            cv2.destroyAllWindows()
            
            # Print statistics
            elapsed = time.time() - self.start_time
            avg_fps = self.frame_count / elapsed if elapsed > 0 else 0
            logger.info(f"Session statistics:")
            logger.info(f"  Total frames: {self.frame_count}")
            logger.info(f"  Duration: {elapsed:.2f}s")
            logger.info(f"  Average FPS: {avg_fps:.2f}")
            
        except Exception as e:
            logger.error(f"Camera mode failed: {e}")
            raise IntegratedSystemError(f"Camera error: {e}")
    
    def process_video(self, video_path: str, output_path: Optional[str] = None):
        """
        Process video file.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
        """
        logger.info(f"Processing video: {video_path}")
        
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise IntegratedSystemError(f"Cannot open video: {video_path}")
            
            # Get video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Setup output writer if needed
            writer = None
            if output_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            logger.info(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                result_frame, persons = self.process_frame(frame)
                
                # Write output
                if writer:
                    writer.write(result_frame)
                
                # Display progress
                if self.frame_count % 30 == 0:
                    progress = (self.frame_count / total_frames) * 100
                    logger.info(f"Progress: {self.frame_count}/{total_frames} ({progress:.1f}%)")
            
            cap.release()
            if writer:
                writer.release()
            
            logger.info(f"Video processing complete: {self.frame_count} frames")
            
        except Exception as e:
            logger.error(f"Video processing failed: {e}")
            raise IntegratedSystemError(f"Video error: {e}")
    
    def cleanup(self):
        """Release resources."""
        if hasattr(self, 'pose_estimator') and self.pose_estimator:
            self.pose_estimator.close()
        
        logger.info("System cleanup complete")


if __name__ == "__main__":
    # Example usage
    try:
        system = IntegratedSystem()
        system.run_camera()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"System error: {e}")
    finally:
        if 'system' in locals():
            system.cleanup()

"""
Face Data Collection Script
===========================
Collect face images from camera for training.
"""

import cv2
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.config_manager import ConfigManager
from src.utils.logger import setup_logging, get_logger
from src.utils.camera_utils import Camera, FPSCounter
from src.utils.face_utils import FaceDetector

# Initialize
config = ConfigManager.get_instance()
setup_logging(level="INFO")
logger = get_logger(__name__)


def collect_face_data():
    """Collect face images for a person."""
    
    logger.info("=" * 60)
    logger.info("Face Data Collection")
    logger.info("=" * 60)
    
    # Get person name
    person_name = input("\n👤 Enter person name: ").strip().replace(" ", "_")
    
    if not person_name:
        logger.error("Person name cannot be empty")
        return
    
    # Create person directory
    person_dir = config.paths.dataset / person_name
    person_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Saving images to: {person_dir}")
    
    # Get number of samples
    try:
        num_samples = int(input(f"📸 Number of samples to collect (default: 100): ") or "100")
    except ValueError:
        num_samples = 100
    
    logger.info(f"Will collect {num_samples} face images")
    logger.info("\n📋 Instructions:")
    logger.info("  - Look at the camera")
    logger.info("  - Move your head slightly for variety")
    logger.info("  - Good lighting helps")
    logger.info("  - Press 'q' to quit early")
    
    input("\nPress Enter to start...")
    
    try:
        # Initialize components
        detector = FaceDetector(
            model_path=config.paths.yolo_model,
            min_face_size=config.face_detection.min_face_size
        )
        
        camera = Camera(
            device_id=config.camera.device_id,
            width=config.camera.width,
            height=config.camera.height
        )
        
        fps_counter = FPSCounter()
        saved_count = 0
        frame_count = 0
        
        logger.info("\n🎥 Camera started...")
        
        with camera:
            for frame in camera.stream():
                frame_count += 1
                fps_counter.update()
                
                # Detect faces
                faces = detector.detect_faces(frame, max_faces=1)
                
                # Draw on frame
                display_frame = frame.copy()
                
                if faces:
                    face = faces[0]  # Use largest/first face
                    
                    # Draw bounding box
                    x1, y1, x2, y2 = face.bbox
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Save face every few frames
                    if frame_count % 3 == 0 and saved_count < num_samples:
                        # Resize face
                        face_img = cv2.resize(
                            face.image,
                            (config.face_detection.image_size, config.face_detection.image_size)
                        )
                        
                        # Save
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S%f")
                        filename = f"{person_name}_{timestamp}.jpg"
                        filepath = person_dir / filename
                        cv2.imwrite(str(filepath), face_img)
                        
                        saved_count += 1
                        logger.info(f"✓ Saved {saved_count}/{num_samples}")
                    
                    # Show progress on frame
                    progress_text = f"Captured: {saved_count}/{num_samples}"
                    cv2.putText(
                        display_frame, progress_text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )
                else:
                    # No face detected
                    cv2.putText(
                        display_frame, "No face detected",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
                    )
                
                # Show FPS
                display_frame = fps_counter.draw_fps(display_frame)
                
                # Display
                cv2.imshow("Face Collection (Press 'q' to quit)", display_frame)
                
                # Check for quit or completion
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("Stopped by user")
                    break
                
                if saved_count >= num_samples:
                    logger.info(f"✓ Collection complete!")
                    break
        
        cv2.destroyAllWindows()
        
        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("Collection Summary")
        logger.info("=" * 60)
        logger.info(f"Person: {person_name}")
        logger.info(f"Images collected: {saved_count}")
        logger.info(f"Saved to: {person_dir}")
        logger.info("=" * 60)
        
        if saved_count > 0:
            logger.info("\n✓ Next step: Train the face recognition model")
            logger.info("  Run: python -m src.scripts.train_face_recognizer")
        
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    except Exception as e:
        logger.error(f"Error during collection: {e}", exc_info=True)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    collect_face_data()

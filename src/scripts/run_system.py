"""
Run Integrated CV System
========================
Main script to run the complete computer vision system.
"""

import sys
from pathlib import Path
import argparse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.integrated_system import IntegratedSystem
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Computer Vision System - Face Recognition, Pose, and Action"
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration file (default: config/config.yaml)'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['camera', 'video'],
        default='camera',
        help='Running mode: camera (live) or video (file)'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default=None,
        help='Input video file path (for video mode)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output video file path (for video mode)'
    )
    
    parser.add_argument(
        '--device',
        type=int,
        default=None,
        help='Camera device ID (overrides config)'
    )
    
    parser.add_argument(
        '--no-pose',
        action='store_true',
        help='Disable pose estimation'
    )
    
    parser.add_argument(
        '--no-action',
        action='store_true',
        help='Disable action recognition'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    try:
        # Initialize system
        logger.info("Initializing Computer Vision System...")
        system = IntegratedSystem(config_path=args.config)
        
        # Override config with command line args
        if args.device is not None:
            system.config.set('camera.device_id', args.device)
        
        if args.no_pose:
            system.config.set('pose_estimation.enabled', False)
        
        if args.no_action:
            system.config.set('action_recognition.enabled', False)
        
        # Run system based on mode
        if args.mode == 'camera':
            logger.info("Starting camera mode...")
            logger.info("Controls:")
            logger.info("  - Press 'q' to quit")
            logger.info("  - Press 's' to save current frame")
            system.run_camera()
        
        elif args.mode == 'video':
            if not args.input:
                logger.error("Video mode requires --input argument")
                return
            
            logger.info(f"Processing video: {args.input}")
            system.process_video(args.input, args.output)
        
        logger.info("System shutdown complete")
        
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    except Exception as e:
        logger.error(f"System error: {e}", exc_info=True)
    finally:
        if 'system' in locals():
            system.cleanup()


if __name__ == "__main__":
    main()

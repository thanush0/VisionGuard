"""
Multi-Person Tracking Module
============================
Tracks multiple people across frames and associates face, pose, and action data.
Uses IoU-based tracking for robust multi-person handling.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import logging
from collections import defaultdict

from src.utils.face_utils import Face
from src.utils.pose_utils import PoseLandmarks

logger = logging.getLogger(__name__)


@dataclass
class Person:
    """
    Represents a tracked person with associated data.
    
    Attributes:
        person_id: Unique identifier
        face: Detected face (if available)
        pose: Detected pose landmarks (if available)
        action: Recognized action
        action_confidence: Action confidence score
        track_age: Number of frames tracked
        hits: Number of successful detections
        time_since_update: Frames since last update
    """
    person_id: int
    face: Optional[Face] = None
    pose: Optional[PoseLandmarks] = None
    action: str = "Unknown"
    action_confidence: float = 0.0
    track_age: int = 0
    hits: int = 0
    time_since_update: int = 0
    history: List[Tuple[int, int]] = field(default_factory=list)  # Center positions
    
    @property
    def center(self) -> Optional[Tuple[int, int]]:
        """Get center position of person (from face bbox)."""
        if self.face:
            return self.face.center
        return None
    
    @property
    def bbox(self) -> Optional[Tuple[int, int, int, int]]:
        """Get bounding box (from face)."""
        if self.face:
            return self.face.bbox
        return None
    
    @property
    def identity(self) -> str:
        """Get person identity (from face recognition)."""
        if self.face and self.face.identity:
            return self.face.identity
        return "Unknown"
    
    def update(
        self,
        face: Optional[Face] = None,
        pose: Optional[PoseLandmarks] = None,
        action: Optional[str] = None,
        action_confidence: Optional[float] = None
    ):
        """
        Update person data.
        
        Args:
            face: New face detection
            pose: New pose landmarks
            action: Recognized action
            action_confidence: Action confidence
        """
        if face:
            self.face = face
            self.history.append(face.center)
            if len(self.history) > 30:  # Keep last 30 positions
                self.history.pop(0)
        
        if pose:
            self.pose = pose
        
        if action:
            self.action = action
        
        if action_confidence is not None:
            self.action_confidence = action_confidence
        
        self.hits += 1
        self.time_since_update = 0
        self.track_age += 1
    
    def mark_missed(self):
        """Mark that person was not detected in current frame."""
        self.time_since_update += 1
        self.track_age += 1
    
    def is_confirmed(self, min_hits: int = 3) -> bool:
        """Check if track is confirmed."""
        return self.hits >= min_hits
    
    def is_stale(self, max_age: int = 30) -> bool:
        """Check if track is stale (not updated for too long)."""
        return self.time_since_update > max_age
    
    def get_status_text(self) -> str:
        """Get formatted status text for display."""
        identity = self.identity
        action = self.action
        
        text = f"{identity}"
        if self.action_confidence > 0.0:
            text += f" - {action} ({self.action_confidence*100:.0f}%)"
        else:
            text += f" - {action}"
        
        return text
    
    def __repr__(self) -> str:
        return f"Person(id={self.person_id}, identity='{self.identity}', action='{self.action}')"


class PersonTracker:
    """
    Multi-person tracker with face-pose-action association.
    
    Uses IoU-based matching to track people across frames.
    """
    
    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        pose_association_threshold: float = 200.0
    ):
        """
        Initialize person tracker.
        
        Args:
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum detections before confirmed track
            iou_threshold: IoU threshold for face matching
            pose_association_threshold: Distance threshold for pose association (pixels)
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.pose_association_threshold = pose_association_threshold
        
        self.persons: Dict[int, Person] = {}
        self.next_id = 0
        self.frame_count = 0
        
        logger.info(f"Person tracker initialized (max_age={max_age}, min_hits={min_hits})")
    
    def update(
        self,
        faces: List[Face],
        poses: List[PoseLandmarks]
    ) -> List[Person]:
        """
        Update tracker with new detections.
        
        Args:
            faces: Detected faces in current frame
            poses: Detected poses in current frame
            
        Returns:
            List of tracked persons (only confirmed tracks)
        """
        self.frame_count += 1
        
        # Match faces to existing tracks
        matched_ids, unmatched_faces = self._match_faces(faces)
        
        # Update matched tracks
        for person_id, face in matched_ids.items():
            self.persons[person_id].update(face=face)
        
        # Create new tracks for unmatched faces
        for face in unmatched_faces:
            new_id = self._create_track(face)
        
        # Associate poses with persons
        self._associate_poses(poses)
        
        # Mark unmatched tracks as missed
        for person_id, person in self.persons.items():
            if person_id not in matched_ids:
                person.mark_missed()
        
        # Remove stale tracks
        self._remove_stale_tracks()
        
        # Return only confirmed tracks
        confirmed = [p for p in self.persons.values() if p.is_confirmed(self.min_hits)]
        
        logger.debug(f"Tracking {len(confirmed)} confirmed persons")
        
        return confirmed
    
    def _match_faces(
        self,
        faces: List[Face]
    ) -> Tuple[Dict[int, Face], List[Face]]:
        """
        Match faces to existing tracks using IoU.
        
        Args:
            faces: Detected faces
            
        Returns:
            (matched_dict, unmatched_faces)
        """
        if not self.persons or not faces:
            return {}, faces
        
        # Calculate IoU matrix
        person_ids = list(self.persons.keys())
        iou_matrix = np.zeros((len(person_ids), len(faces)))
        
        for i, person_id in enumerate(person_ids):
            person = self.persons[person_id]
            if person.bbox is None:
                continue
            
            for j, face in enumerate(faces):
                iou_matrix[i, j] = self._calculate_iou(person.bbox, face.bbox)
        
        # Hungarian matching (simplified greedy approach)
        matched_ids = {}
        matched_face_indices = set()
        
        # Match based on highest IoU
        while True:
            if iou_matrix.size == 0:
                break
            
            max_iou = iou_matrix.max()
            if max_iou < self.iou_threshold:
                break
            
            i, j = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            person_id = person_ids[i]
            
            matched_ids[person_id] = faces[j]
            matched_face_indices.add(j)
            
            # Remove matched row and column
            iou_matrix[i, :] = -1
            iou_matrix[:, j] = -1
        
        # Get unmatched faces
        unmatched_faces = [f for i, f in enumerate(faces) if i not in matched_face_indices]
        
        return matched_ids, unmatched_faces
    
    def _calculate_iou(
        self,
        bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int]
    ) -> float:
        """
        Calculate Intersection over Union between two bounding boxes.
        
        Args:
            bbox1: (x1, y1, x2, y2)
            bbox2: (x1, y1, x2, y2)
            
        Returns:
            IoU value [0, 1]
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _associate_poses(self, poses: List[PoseLandmarks]):
        """
        Associate pose landmarks with tracked persons.
        
        Uses spatial proximity between face center and pose center.
        
        Args:
            poses: Detected poses
        """
        if not poses or not self.persons:
            return
        
        # Calculate distance matrix
        person_ids = list(self.persons.keys())
        distance_matrix = np.full((len(person_ids), len(poses)), np.inf)
        
        for i, person_id in enumerate(person_ids):
            person = self.persons[person_id]
            if person.center is None:
                continue
            
            face_center = np.array(person.center)
            
            for j, pose in enumerate(poses):
                # Get pose center (average of shoulder landmarks)
                # MediaPipe landmark indices: 11=left_shoulder, 12=right_shoulder
                left_shoulder = pose.get_xy(11)
                right_shoulder = pose.get_xy(12)
                pose_center = np.array([
                    (left_shoulder[0] + right_shoulder[0]) / 2,
                    (left_shoulder[1] + right_shoulder[1]) / 2
                ])
                
                # Calculate distance
                distance = np.linalg.norm(face_center - pose_center)
                distance_matrix[i, j] = distance
        
        # Match poses to persons (greedy)
        matched_pose_indices = set()
        
        for _ in range(min(len(person_ids), len(poses))):
            if np.all(np.isinf(distance_matrix)):
                break
            
            min_dist = distance_matrix.min()
            if min_dist > self.pose_association_threshold:
                break
            
            i, j = np.unravel_index(distance_matrix.argmin(), distance_matrix.shape)
            person_id = person_ids[i]
            
            self.persons[person_id].update(pose=poses[j])
            matched_pose_indices.add(j)
            
            # Remove matched
            distance_matrix[i, :] = np.inf
            distance_matrix[:, j] = np.inf
    
    def _create_track(self, face: Face) -> int:
        """
        Create new track for a person.
        
        Args:
            face: Detected face
            
        Returns:
            New person ID
        """
        person_id = self.next_id
        self.next_id += 1
        
        person = Person(person_id=person_id, face=face)
        person.update(face=face)
        
        self.persons[person_id] = person
        
        logger.debug(f"Created new track: {person_id}")
        
        return person_id
    
    def _remove_stale_tracks(self):
        """Remove tracks that haven't been updated recently."""
        stale_ids = [
            pid for pid, person in self.persons.items()
            if person.is_stale(self.max_age)
        ]
        
        for pid in stale_ids:
            del self.persons[pid]
            logger.debug(f"Removed stale track: {pid}")
    
    def get_person(self, person_id: int) -> Optional[Person]:
        """
        Get person by ID.
        
        Args:
            person_id: Person identifier
            
        Returns:
            Person object or None
        """
        return self.persons.get(person_id)
    
    def get_all_persons(self) -> List[Person]:
        """Get all tracked persons."""
        return list(self.persons.values())
    
    def get_confirmed_persons(self) -> List[Person]:
        """Get only confirmed persons."""
        return [p for p in self.persons.values() if p.is_confirmed(self.min_hits)]
    
    def reset(self):
        """Reset tracker state."""
        self.persons.clear()
        self.next_id = 0
        self.frame_count = 0
        logger.info("Tracker reset")
    
    def __repr__(self) -> str:
        confirmed = len(self.get_confirmed_persons())
        total = len(self.persons)
        return f"PersonTracker(persons={total}, confirmed={confirmed})"


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    print("Person tracker module loaded successfully")
    print("\nAvailable classes:")
    print("  - Person: Data class for tracked person")
    print("  - PersonTracker: Multi-person tracking with face-pose association")

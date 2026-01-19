"""
Tests for Person Tracker Module
================================
"""

import pytest
import numpy as np

from src.core.person_tracker import Person, PersonTracker


class TestPersonClass:
    """Tests for Person data class."""
    
    def test_person_initialization(self):
        """Test Person object initialization."""
        person = Person(person_id=1)
        
        assert person.person_id == 1
        assert person.face is None
        assert person.pose is None
        assert person.action == "Unknown"
        assert person.action_confidence == 0.0
        assert person.track_age == 0
        assert person.hits == 0
    
    def test_person_update(self, sample_face):
        """Test updating person data."""
        person = Person(person_id=1)
        
        person.update(face=sample_face, action="Walking", action_confidence=0.85)
        
        assert person.face == sample_face
        assert person.action == "Walking"
        assert person.action_confidence == 0.85
        assert person.hits == 1
        assert person.time_since_update == 0
    
    def test_person_mark_missed(self):
        """Test marking person as missed."""
        person = Person(person_id=1)
        
        person.mark_missed()
        
        assert person.time_since_update == 1
        assert person.track_age == 1
    
    def test_person_is_confirmed(self):
        """Test track confirmation."""
        person = Person(person_id=1)
        
        assert not person.is_confirmed(min_hits=3)
        
        # Add hits
        for _ in range(3):
            person.update()
        
        assert person.is_confirmed(min_hits=3)
    
    def test_person_is_stale(self):
        """Test stale track detection."""
        person = Person(person_id=1)
        
        assert not person.is_stale(max_age=5)
        
        # Mark as missed multiple times
        for _ in range(10):
            person.mark_missed()
        
        assert person.is_stale(max_age=5)
    
    def test_person_identity(self, sample_face):
        """Test getting person identity."""
        person = Person(person_id=1, face=sample_face)
        
        assert person.identity == "Test_Person"
    
    def test_person_center(self, sample_face):
        """Test getting person center."""
        person = Person(person_id=1, face=sample_face)
        
        assert person.center == sample_face.center


class TestPersonTracker:
    """Tests for PersonTracker."""
    
    def test_tracker_initialization(self):
        """Test tracker initialization."""
        tracker = PersonTracker(max_age=30, min_hits=3)
        
        assert tracker.max_age == 30
        assert tracker.min_hits == 3
        assert len(tracker.persons) == 0
        assert tracker.next_id == 0
    
    def test_tracker_update_single_face(self, sample_face):
        """Test tracking single face."""
        tracker = PersonTracker()
        
        persons = tracker.update([sample_face], [])
        
        # First detection might not be confirmed yet
        assert len(tracker.persons) == 1
    
    def test_tracker_update_multiple_frames(self, sample_face):
        """Test tracking across multiple frames."""
        tracker = PersonTracker(min_hits=2)
        
        # Frame 1
        tracker.update([sample_face], [])
        
        # Frame 2
        tracker.update([sample_face], [])
        
        # Frame 3
        persons = tracker.update([sample_face], [])
        
        # Should have one confirmed person
        assert len(persons) >= 1
        assert persons[0].hits >= 2
    
    def test_tracker_remove_stale_tracks(self, sample_face):
        """Test removal of stale tracks."""
        tracker = PersonTracker(max_age=5)
        
        # Create track
        tracker.update([sample_face], [])
        assert len(tracker.persons) == 1
        
        # Update without detection for multiple frames
        for _ in range(10):
            tracker.update([], [])
        
        # Stale track should be removed
        assert len(tracker.persons) == 0
    
    def test_tracker_multiple_people(self, sample_faces):
        """Test tracking multiple people."""
        tracker = PersonTracker(min_hits=1)
        
        persons = tracker.update(sample_faces, [])
        
        # Should create tracks for all faces
        assert len(tracker.persons) >= len(sample_faces)
    
    def test_tracker_reset(self, sample_face):
        """Test tracker reset."""
        tracker = PersonTracker()
        
        tracker.update([sample_face], [])
        assert len(tracker.persons) > 0
        
        tracker.reset()
        
        assert len(tracker.persons) == 0
        assert tracker.next_id == 0
        assert tracker.frame_count == 0
    
    def test_tracker_get_person(self, sample_face):
        """Test getting specific person."""
        tracker = PersonTracker()
        
        tracker.update([sample_face], [])
        person_id = list(tracker.persons.keys())[0]
        
        person = tracker.get_person(person_id)
        assert person is not None
        assert person.person_id == person_id
    
    def test_tracker_get_confirmed_persons(self, sample_face):
        """Test getting only confirmed persons."""
        tracker = PersonTracker(min_hits=3)
        
        # Frame 1
        tracker.update([sample_face], [])
        confirmed = tracker.get_confirmed_persons()
        assert len(confirmed) == 0
        
        # Frame 2
        tracker.update([sample_face], [])
        
        # Frame 3
        tracker.update([sample_face], [])
        confirmed = tracker.get_confirmed_persons()
        assert len(confirmed) >= 1
    
    def test_iou_calculation(self):
        """Test IoU calculation."""
        tracker = PersonTracker()
        
        bbox1 = (0, 0, 100, 100)
        bbox2 = (50, 50, 150, 150)
        
        iou = tracker._calculate_iou(bbox1, bbox2)
        
        assert 0 <= iou <= 1
        assert iou > 0  # Should have some overlap
        
        # No overlap
        bbox3 = (200, 200, 300, 300)
        iou_no_overlap = tracker._calculate_iou(bbox1, bbox3)
        assert iou_no_overlap == 0.0
        
        # Perfect overlap
        iou_perfect = tracker._calculate_iou(bbox1, bbox1)
        assert iou_perfect == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

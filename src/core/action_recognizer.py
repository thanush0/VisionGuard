"""
Action Recognition Module
=========================
ML-based action recognition using LSTM on pose sequences.
Temporal modeling for robust action classification.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from collections import deque
import logging

from src.utils.pose_utils import PoseLandmarks, PoseFeatureExtractor
from src.utils.model_utils import load_pytorch_model, save_pytorch_model

logger = logging.getLogger(__name__)


class ActionRecognitionError(Exception):
    """Custom exception for action recognition errors."""
    pass


class ActionLSTM(nn.Module):
    """
    LSTM model for action recognition from pose sequences.
    
    Architecture:
        - Input: Sequence of pose features
        - Bidirectional LSTM layers
        - Fully connected classifier
        - Softmax output
    """
    
    def __init__(
        self,
        input_size: int = 66,  # 33 landmarks * 2 (x, y)
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 7,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        """
        Initialize LSTM model.
        
        Args:
            input_size: Size of input features
            hidden_size: LSTM hidden state size
            num_layers: Number of LSTM layers
            num_classes: Number of action classes
            dropout: Dropout probability
            bidirectional: Use bidirectional LSTM
        """
        super(ActionLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # Fully connected layer
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_size)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # LSTM forward
        lstm_out, _ = self.lstm(x)
        
        # Use last timestep output
        last_output = lstm_out[:, -1, :]
        
        # Classifier
        logits = self.fc(last_output)
        
        return logits


class ActionRecognizer:
    """
    Action recognizer with temporal modeling.
    
    Maintains a sliding window of pose sequences for classification.
    """
    
    def __init__(
        self,
        model_path: Optional[Path] = None,
        action_classes: List[str] = None,
        sequence_length: int = 30,
        confidence_threshold: float = 0.6,
        device: Optional[str] = None,
        mode: str = 'ml'
    ):
        """
        Initialize action recognizer.
        
        Args:
            model_path: Path to trained LSTM model
            action_classes: List of action class names
            sequence_length: Number of frames in sequence
            confidence_threshold: Minimum confidence for classification
            device: Device to use
            mode: Recognition mode ('ml' or 'rule_based')
        """
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold
        self.mode = mode
        
        # Default action classes
        if action_classes is None:
            self.action_classes = [
                "Standing", "Sitting", "Walking",
                "Waving", "Running", "Jumping", "Unknown"
            ]
        else:
            self.action_classes = action_classes
        
        self.num_classes = len(self.action_classes)
        
        # Pose sequence buffer (per person)
        self.pose_sequences: Dict[int, deque] = {}
        
        # Initialize device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        # Initialize model
        self.model = None
        if mode == 'ml' and model_path and model_path.exists():
            self._load_model(model_path)
        
        logger.info(f"Action recognizer initialized (mode={mode}, device={device})")
    
    def _load_model(self, model_path: Path):
        """Load trained LSTM model."""
        try:
            logger.info(f"Loading action recognition model from: {model_path}")
            
            # Create model instance
            self.model = ActionLSTM(
                input_size=66,  # 33 landmarks * 2
                hidden_size=128,
                num_layers=2,
                num_classes=self.num_classes,
                dropout=0.3,
                bidirectional=True
            )
            
            # Load weights
            self.model = load_pytorch_model(
                self.model,
                model_path,
                self.device,
                "action LSTM"
            )
            
            logger.info("Action recognition model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load action model: {e}")
            logger.warning("Falling back to rule-based recognition")
            self.mode = 'rule_based'
    
    def add_pose(self, person_id: int, landmarks: PoseLandmarks):
        """
        Add pose to sequence buffer for a person.
        
        Args:
            person_id: Person identifier
            landmarks: Pose landmarks
        """
        if person_id not in self.pose_sequences:
            self.pose_sequences[person_id] = deque(maxlen=self.sequence_length)
        
        # Extract features
        features = PoseFeatureExtractor.extract_normalized_features(landmarks)
        self.pose_sequences[person_id].append(features)
    
    def recognize(self, person_id: int) -> Tuple[str, float]:
        """
        Recognize action for a person.
        
        Args:
            person_id: Person identifier
            
        Returns:
            (action_label, confidence)
        """
        if person_id not in self.pose_sequences:
            return "Unknown", 0.0
        
        sequence = self.pose_sequences[person_id]
        
        if len(sequence) < self.sequence_length:
            return "Unknown", 0.0
        
        if self.mode == 'ml' and self.model is not None:
            return self._recognize_ml(sequence)
        else:
            return self._recognize_rule_based(sequence)
    
    def _recognize_ml(self, sequence: deque) -> Tuple[str, float]:
        """
        ML-based recognition using LSTM.
        
        Args:
            sequence: Pose sequence
            
        Returns:
            (action_label, confidence)
        """
        try:
            # Convert to tensor
            sequence_array = np.array(list(sequence))
            sequence_tensor = torch.FloatTensor(sequence_array).unsqueeze(0)
            sequence_tensor = sequence_tensor.to(self.device)
            
            # Inference
            with torch.no_grad():
                logits = self.model(sequence_tensor)
                probabilities = torch.softmax(logits, dim=1)
                confidence, prediction = torch.max(probabilities, dim=1)
            
            confidence = confidence.item()
            prediction = prediction.item()
            
            # Apply threshold
            if confidence < self.confidence_threshold:
                return "Unknown", confidence
            
            action = self.action_classes[prediction]
            return action, confidence
            
        except Exception as e:
            logger.error(f"ML recognition failed: {e}")
            return "Unknown", 0.0
    
    def _recognize_rule_based(self, sequence: deque) -> Tuple[str, float]:
        """
        Rule-based recognition (fallback).
        
        Args:
            sequence: Pose sequence
            
        Returns:
            (action_label, confidence)
        """
        # Use most recent pose
        latest_features = sequence[-1]
        
        # Simple heuristics based on feature values
        # This is simplified - real implementation would analyze the full sequence
        
        # Check if hands are up (waving)
        if np.mean(latest_features[18:22]) < 0.3:  # Wrist y-coordinates
            return "Waving", 0.7
        
        # Check if sitting (hip/knee position)
        if np.mean(latest_features[46:50]) > 0.6:
            return "Sitting", 0.7
        
        # Default to standing
        return "Standing", 0.6
    
    def reset_sequence(self, person_id: int):
        """
        Reset pose sequence for a person.
        
        Args:
            person_id: Person identifier
        """
        if person_id in self.pose_sequences:
            del self.pose_sequences[person_id]
    
    def clear_all_sequences(self):
        """Clear all pose sequences."""
        self.pose_sequences.clear()
    
    def get_sequence_length(self, person_id: int) -> int:
        """
        Get current sequence length for a person.
        
        Args:
            person_id: Person identifier
            
        Returns:
            Sequence length
        """
        if person_id in self.pose_sequences:
            return len(self.pose_sequences[person_id])
        return 0


class ActionTrainer:
    """Trainer for action recognition LSTM model."""
    
    def __init__(
        self,
        model: ActionLSTM,
        learning_rate: float = 0.001,
        device: str = 'cuda'
    ):
        """
        Initialize trainer.
        
        Args:
            model: LSTM model instance
            learning_rate: Learning rate
            device: Device to use
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average loss
        """
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (sequences, labels) in enumerate(train_loader):
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(sequences)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(
        self,
        val_loader: torch.utils.data.DataLoader
    ) -> Tuple[float, float]:
        """
        Evaluate model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            (loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(sequences)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total if total > 0 else 0
        
        return avg_loss, accuracy


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Action recognizer module loaded successfully")
    print("\nAvailable classes:")
    print("  - ActionLSTM: LSTM model for action recognition")
    print("  - ActionRecognizer: Action recognition pipeline")
    print("  - ActionTrainer: Training utilities")

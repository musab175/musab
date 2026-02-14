"""
Sequence recorder module - CONTINUOUS RECORDING MODE
Automatically starts next recording after saving
"""

# recording/modules/sequence_recorder.py - UPDATED

import numpy as np
import os
from pathlib import Path
import time

class SequenceRecorder:
    def __init__(self, config, output_dir):  # output_dir is now training_dir
        self.config = config
        self.output_dir = Path(output_dir)  # This will be training/data/raw
        self.sequence_length = config['sequence_length']
        self.feature_dim = config['feature_dim']
        self.samples_per_class = config['samples_per_class']
        
        # Recording state
        self.is_recording = False
        self.continuous_mode = True
        self.recording_start_time = 0
        self.current_sequence = []
        
        # Class management
        self.classes = None
        self.current_class_idx = 0
        self.current_class = ""
        
        # File management
        self.overwrite_protection = config['overwrite_protection']
        self.auto_increment = config['auto_increment']
        
        # Stats
        self.sequences_saved = 0
        self.last_save_time = 0
    
    def set_classes(self, classes):
        """Set available classes for recording"""
        self.classes = classes
        if classes:
            self.current_class = classes[0]
    
    def next_class(self):
        """Switch to next class"""
        if self.classes:
            self.current_class_idx = (self.current_class_idx + 1) % len(self.classes)
            self.current_class = self.classes[self.current_class_idx]
            return self.current_class
        return None
    
    def previous_class(self):
        """Switch to previous class"""
        if self.classes:
            self.current_class_idx = (self.current_class_idx - 1) % len(self.classes)
            self.current_class = self.classes[self.current_class_idx]
            return self.current_class
        return None
    
    def start_recording(self):
        """Start recording a sequence"""
        self.is_recording = True
        self.recording_start_time = time.time()
        self.current_sequence = []
        return True
    
    def stop_recording(self):
        """Stop recording and return the sequence"""
        self.is_recording = False
        sequence_length = len(self.current_sequence)
        
        if sequence_length > 0:
            sequence = np.array(self.current_sequence)
            
            # Pad if too short
            if sequence_length < self.sequence_length:
                pad_length = self.sequence_length - sequence_length
                pad = np.zeros((pad_length, sequence.shape[1]))
                sequence = np.vstack([sequence, pad])
            elif sequence_length > self.sequence_length:
                sequence = sequence[:self.sequence_length]
            
            return sequence
        return None
    
    def add_frame(self, landmarks):
        """Add landmarks to current sequence"""
        if self.is_recording:
            self.current_sequence.append(landmarks)
            return True
        return False
    
    def get_sequence_progress(self):
        """Get progress of current sequence"""
        return len(self.current_sequence)
    
    def get_class_progress(self):
        """Get recording progress for current class"""
        class_dir = self.output_dir / self.current_class
        if class_dir.exists():
            count = len(list(class_dir.glob("*.npy")))
            return count, self.samples_per_class
        return 0, self.samples_per_class
    
    def get_recording_duration(self):
        """Get current recording duration in seconds"""
        if self.is_recording and self.recording_start_time > 0:
            return time.time() - self.recording_start_time
        return 0
    
    def toggle_continuous_mode(self):
        """Toggle continuous recording mode on/off"""
        self.continuous_mode = not self.continuous_mode
        return self.continuous_mode
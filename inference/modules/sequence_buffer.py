"""
Sequence Buffer Module - Inference only
Manages the 30-frame sliding window
"""

import numpy as np
from collections import deque

class SequenceBuffer:
    def __init__(self, config):
        self.sequence_length = config['sequence_length']
        self.feature_dim = config['feature_dim']
        self.frame_skip = config['frame_skip']
        
        # Main buffer
        self.buffer = deque(maxlen=self.sequence_length)
        
        # Frame counter for skipping
        self.frame_counter = 0
        self.frames_processed = 0
        
    def add(self, landmarks):
        """
        Add landmarks to buffer with frame skipping
        Returns: bool - whether frame was added
        """
        self.frame_counter += 1
        
        # Frame skipping
        if self.frame_counter % self.frame_skip != 0:
            return False
        
        # Validate shape
        if landmarks.shape[0] != self.feature_dim:
            print(f"Warning: Expected {self.feature_dim}, got {landmarks.shape[0]}")
            return False
        
        self.buffer.append(landmarks)
        self.frames_processed += 1
        return True
    
    def is_ready(self):
        """Check if buffer has 30 frames"""
        return len(self.buffer) == self.sequence_length
    
    def get(self):
        """Get sequence with batch dimension"""
        if not self.is_ready():
            return None
        
        sequence = np.array(self.buffer)
        return np.expand_dims(sequence, axis=0)
    
    def length(self):
        return len(self.buffer)
    
    def reset(self):
        self.buffer.clear()
        self.frame_counter = 0
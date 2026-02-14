"""
Confidence Filter Module - Inference only
FIXED: Proper smoothing, cooldown, and reset logic
"""

import numpy as np
from collections import deque
import time

class ConfidenceFilter:
    def __init__(self, config, classes):
        self.config = config
        self.classes = classes
        self.num_classes = len(classes)
        
        # ============= FIXED: Better thresholds =============
        self.confidence_threshold = 0.90  # Increased from 0.85
        self.confidence_gap_threshold = 0.25  # Increased from 0.20
        
        # ============= FIXED: Larger smoothing window =============
        self.smoothing_window = 10  # Increased from 5
        self.prediction_buffer = deque(maxlen=self.smoothing_window)
        
        # ============= FIXED: Longer cooldown but better logic =============
        self.cooldown_seconds = 1.5  # Reduced from 2.0
        self.last_prediction_time = 0
        self.last_spoken_label = None
        
        # ============= NEW: Prediction history for stability =============
        self.consecutive_predictions = 0
        self.required_consecutive = 3  # Require 3 same predictions in a row
        self.current_stable_label = "NO_SIGN"
        self.current_stable_confidence = 0.0
        
        # Current state
        self.current_label = "NO_SIGN"
        self.current_confidence = 0.0
        
    def apply_thresholds(self, probabilities):
        """Apply confidence and gap thresholds"""
        sorted_idx = np.argsort(probabilities)[::-1]
        top1_idx = sorted_idx[0]
        top2_idx = sorted_idx[1]
        
        top1_conf = probabilities[top1_idx]
        top2_conf = probabilities[top2_idx]
        gap = top1_conf - top2_conf
        
        if top1_conf >= self.confidence_threshold and gap >= self.confidence_gap_threshold:
            return True, top1_idx, top1_conf
        return False, None, 0.0
    
    def smooth(self, probabilities):
        """Temporal smoothing with exponential moving average"""
        self.prediction_buffer.append(probabilities)
        
        if len(self.prediction_buffer) < 3:
            return probabilities
        
        # Weighted average - newer predictions have higher weight
        weights = np.linspace(0.5, 1.0, len(self.prediction_buffer))
        weights = weights / weights.sum()
        
        smoothed = np.average(np.array(self.prediction_buffer), axis=0, weights=weights)
        return smoothed / np.sum(smoothed)
    
    def update(self, raw_probabilities):
        """
        Main update function - FIXED for stability
        Returns: (should_speak, label, confidence)
        """
        # 1. Smooth
        smoothed = self.smooth(raw_probabilities)
        
        # 2. Apply thresholds
        is_valid, idx, confidence = self.apply_thresholds(smoothed)
        
        if not is_valid:
            # Reset consecutive counter
            self.consecutive_predictions = 0
            self.current_stable_label = "NO_SIGN"
            self.current_stable_confidence = 0.0
            self.current_label = "NO_SIGN"
            self.current_confidence = 0.0
            return False, "NO_SIGN", 0.0
        
        # 3. Get label
        label = self.classes[idx]
        
        # 4. Check for consecutive same predictions
        if label == self.current_stable_label:
            self.consecutive_predictions += 1
        else:
            self.consecutive_predictions = 1
            self.current_stable_label = label
            self.current_stable_confidence = confidence
        
        # 5. Only consider stable if we have enough consecutive predictions
        if self.consecutive_predictions < self.required_consecutive:
            return False, label, confidence
        
        # 6. Update current display label
        self.current_label = label
        self.current_confidence = self.current_stable_confidence
        
        # 7. Cooldown check - only for speech, not for display
        if label == "NO_SIGN" or label == self.last_spoken_label:
            return False, label, confidence
        
        current_time = time.time()
        if current_time - self.last_prediction_time < self.cooldown_seconds:
            return False, label, confidence
        
        # 8. Valid prediction for speech!
        self.last_prediction_time = current_time
        self.last_spoken_label = label
        
        return True, label, confidence
    
    def reset(self):
        """Reset filter state - FIXED: Clear everything properly"""
        self.prediction_buffer.clear()
        self.last_spoken_label = None
        self.last_prediction_time = 0
        self.current_label = "NO_SIGN"
        self.current_confidence = 0.0
        self.current_stable_label = "NO_SIGN"
        self.current_stable_confidence = 0.0
        self.consecutive_predictions = 0
        print("🔄 Filter reset complete")
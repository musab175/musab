"""
INFERENCE CONFIGURATION - ONLY USED DURING INFERENCE
Completely separate from training config
"""

import os
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from project_config import CLASSES, SEQUENCE_LENGTH, FEATURE_DIM

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"

# ============= MODEL PATHS =============
MODEL_PATHS = {
    'model': ASSETS_DIR / "lstm_model.h5",
    'scaler': ASSETS_DIR / "scaler.pkl",
    'label_encoder': ASSETS_DIR / "label_encoder.pkl",
}

# ============= INFERENCE PARAMETERS =============
INFERENCE_CONFIG = {
    # Sequence buffer
    'sequence_length': SEQUENCE_LENGTH,
    'feature_dim': FEATURE_DIM,
    'actions': CLASSES,# MUST MATCH TRAINING ORDER EXACTLY
    
    # Performance             
    'camera_id': 0,              # Default webcam
    'frame_width': 640,
    'frame_height': 480,
    
    # Confidence filtering
    'confidence_threshold': 0.85,
    'confidence_gap_threshold': 0.20,
    'smoothing_window': 5,       # Consecutive predictions required
    'cooldown_seconds': 2.0,
    
    # Display
    'show_fps': True,
    'show_confidence': True,
    'show_buffer': True,
    # ============= CRITICAL PERFORMANCE FIXES =============
    'frame_skip': 3,           # Process every 3rd frame (3x speedup)
    'use_holistic': True,      # Use single holistic model (2x speedup)
    'model_complexity': 0,     # 0 = fastest, 1 = balanced, 2 = accurate
    'enable_segmentation': False,  # Disable for speed
    'refine_face_landmarks': False, # Disable for speed
    'min_detection_confidence': 0.5,
    'min_tracking_confidence': 0.5,
}

# ============= CLASSES =============
# MUST match training order EXACTLY
CLASSES = ['HELLO_HI', 'THANKS', 'STOP', 'NO_SIGN']
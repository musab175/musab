"""
RECORDING CONFIGURATION
Settings for data collection and sequence recording
"""

# recording/config.py - UPDATED (no OUTPUT_DIR needed)

import os
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from project_config import CLASSES, SEQUENCE_LENGTH, FEATURE_DIM, TRAINING_DATA_PATH
BASE_DIR = Path(__file__).parent

# ============= RECORDING PARAMETERS =============
RECORDING_CONFIG = {
    # Sequence settings
    'sequence_length': 30,
    'feature_dim': 318,
    'fps': 30,
    
    # Camera settings
    'camera_id': 0,
    'frame_width': 640,
    'frame_height': 480,
    
    # Visual feedback
    'show_landmarks': True,
    'show_countdown': True,
    'recording_color': (0, 0, 255),
    'idle_color': (0, 255, 0),
    
    # Data management
    'samples_per_class': 100,
    'auto_increment': True,
    'overwrite_protection': True,
}

# ============= CLASSES TO RECORD =============
CLASSES = ['HELLO_HI', 'THANKS', 'STOP', 'NO_SIGN']

# ============= RECORDING INSTRUCTIONS =============
INSTRUCTIONS = {
    'title': "📹 SIGN LANGUAGE DATA COLLECTION",
    'controls': """
    CONTROLS:
    [SPACE] - Start/Stop recording
    [N]     - Next class
    [P]     - Previous class
    [S]     - Save current sequence
    [C]     - Toggle continuous mode
    [ESC]   - Exit
    """,
}
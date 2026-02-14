"""
TRAINING CONFIGURATION - ONLY USED DURING TRAINING
Completely independent from inference config
"""

import os
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# IMPORT FROM PROJECT_CONFIG - THIS MUST BE THE ONLY PLACE CLASSES IS DEFINED!
from project_config import CLASSES, SEQUENCE_LENGTH, FEATURE_DIM, TRAINING_DATA_PATH

# ============= PATHS =============
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
SAVED_DIR = BASE_DIR / "saved"

# Create directories
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SAVED_DIR, exist_ok=True)

# ============= MODEL ARCHITECTURE =============
MODEL_CONFIG = {
    # Input shape
    'sequence_length': SEQUENCE_LENGTH,
    'feature_dim': FEATURE_DIM,
    
    # LSTM architecture
    'lstm_units': [128, 64],      # Two LSTM layers
    'dropout_rate': 0.5,
    'dense_units': [64, 32],
    
    # Training
    'num_classes': len(CLASSES),            # HELLO, THANKS, STOP, NO_SIGN
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100,
    'early_stopping_patience': 15,
}

# ============= DATA CONFIG =============
DATA_CONFIG = {
    'data_path': Path(TRAINING_DATA_PATH),      # Put your .npy files here
    'processed_path': DATA_DIR / "processed",
    'model_save_path': SAVED_DIR / "lstm_model.h5",
    'scaler_save_path': SAVED_DIR / "scaler.pkl",
    'label_encoder_path': SAVED_DIR / "label_encoder.pkl",
    
    # Augmentation
    'augment': {
        'enabled': True,
        'noise_factor': 0.01,
        'time_warp': 0.1,
        'rotate_range': 5,
        'scale_range': 0.05,
        'multiplier': 3,          # Generate 3x more samples
    }
}
# DEBUG: Print to verify
print(f"🔍 training/config.py: CLASSES = {CLASSES}")
print(f"🔍 training/config.py: Augmentation multiplier = {DATA_CONFIG['augment']['multiplier']}")

# ============= CLASSES =============
# IMPORTANT: Order must match inference
CLASSES = ['HELLO_HI', 'THANKS', 'STOP', 'NO_SIGN']
"""
CNN-Transformer Configuration
FIXED: Added proper path to project_config
"""

import os
import sys
from pathlib import Path

# ============= FIX: Add project root to path =============
# Go up 2 levels: training/CNN/ -> training/ -> project root
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))
print(f"📁 Added project root to path: {project_root}")

# Now this will work!
from project_config import CLASSES, SEQUENCE_LENGTH, FEATURE_DIM, TRAINING_DATA_PATH

# ============= CLASSES - MUST MATCH PROJECT_CONFIG =============
# Use from project_config, don't redefine!
# CLASSES = ['HELLO_HI', 'THANKS', 'STOP', 'NO_SIGN']  # ❌ DON'T DO THIS

# ============= MODEL CONFIG =============
MODEL_CONFIG = {
    'sequence_length': SEQUENCE_LENGTH,  # From project_config
    'feature_dim': FEATURE_DIM,          # From project_config
    'cnn_filters': [64, 128, 256],
    'embed_dim': 128,
    'num_transformer_layers': 4,
    'num_heads': 8,
    'ff_dim': 256,
    'transformer_dropout': 0.2,
    'dense_units': [128, 64],
    'dropout_rate': 0.3,
    'num_classes': len(CLASSES),         # From project_config
    'learning_rate': 0.0005,
    'batch_size': 32,
    'epochs': 150,
    'early_stopping_patience': 20,
}

# ============= DATA CONFIG =============
BASE_DIR = Path(__file__).parent

DATA_CONFIG = {
    'data_path': str(Path(TRAINING_DATA_PATH)),  # From project_config
    'processed_path': str(BASE_DIR / "data" / "processed"),
    'model_save_path': str(BASE_DIR / "saved" / "cnn_transformer_model.keras"),
    'scaler_save_path': str(BASE_DIR / "saved" / "scaler.pkl"),
    'label_encoder_path': str(BASE_DIR / "saved" / "label_encoder.pkl"),
    
    'augment': {
        'enabled': True,
        'noise_factor': 0.01,
        'time_warp': 0.1,
        'rotate_range': 5,
        'scale_range': 0.05,
        'multiplier': 3,
    }
}
print("\n" + "="*60)
print(f"🔧 CNN-Transformer Config Loaded")
print("="*60)
print(f"   Classes: {CLASSES}")
print(f"   Model save path: {DATA_CONFIG['model_save_path']}") # ✅ Now it's a string!
print("="*60 + "\n")
# project_config.py
# SINGLE SOURCE OF TRUTH for all components

"""
SHARED CONFIGURATION - Used by recording, training, and inference
"""
from pathlib import Path

# ============= CLASS ORDER - MUST MATCH EVERYWHERE =============
# This order is used by:
# - Recording: to create folders
# - Training: to encode labels  
# - Inference: to map predictions to class names

CLASSES = ['HELLO_HI', 'THANKS', 'STOP', 'NO_SIGN']
# DO NOT CHANGE THIS ORDER without retraining everything!

# ============= MODEL PARAMETERS =============
SEQUENCE_LENGTH = 30
FEATURE_DIM = 318

# ============= PATHS =============
PROJECT_ROOT = Path(__file__).parent
TRAINING_DATA_PATH = str(PROJECT_ROOT / "training" / "data" / "raw")

# ============= VERIFICATION =============
if __name__ == "__main__":
    print("="*60)
    print("📋 PROJECT CONFIGURATION")
    print("="*60)
    print(f"CLASSES: {CLASSES}")
    print(f"SEQUENCE_LENGTH: {SEQUENCE_LENGTH}")
    print(f"FEATURE_DIM: {FEATURE_DIM}")
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"TRAINING_DATA_PATH: {TRAINING_DATA_PATH}")
    print("="*60)
"""
CNN-TRANSFORMER INFERENCE CONFIGURATION
Optimized for the CNN-Transformer model
Higher thresholds, optimized performance settings
"""

import os
from pathlib import Path

# ============= BASE PATHS =============
BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR.parent / "models"  # Shared MediaPipe models

# ============= MODEL PATHS =============
MODEL_PATHS = {
    'model': ASSETS_DIR / "cnn_transformer_model.keras",
    'scaler': ASSETS_DIR / "scaler.pkl",
    'label_encoder': ASSETS_DIR / "label_encoder.pkl",
}

# ============= CNN-TRANSFORMER INFERENCE CONFIG =============
INFERENCE_CONFIG = {
    # ============= SEQUENCE PARAMETERS =============
    'sequence_length': 30,              # 30 frames per sequence
    'feature_dim': 318,                # 318 landmark features
    
    # ============= PERFORMANCE OPTIMIZATION =============
    'frame_skip': 3,                   # Process every 3rd frame (3x speedup)
    'camera_id': 0,                   # Default webcam
    'frame_width': 640,              # Camera resolution
    'frame_height': 480,            # Camera resolution
    'target_fps': 30,              # Target FPS
    
    # ============= CNN-TRANSFORMER CONFIDENCE THRESHOLDS =============
    # Higher thresholds than LSTM - Transformer is more confident
    'confidence_threshold': 0.85,      # Minimum probability (LSTM: 0.85)
    'confidence_gap_threshold': 0.20,  # Gap between top-1 and top-2 (LSTM: 0.20)
    
    # ============= SMOOTHING & STABILITY =============
    'smoothing_window': 8,            # Number of frames to average (LSTM: 10)
    'required_consecutive': 3,       # Same prediction required N times
    'cooldown_seconds': 1.5,        # Seconds between speech outputs
    
    # ============= DISPLAY SETTINGS =============
    'show_fps': True,
    'show_confidence': True,
    'show_buffer': True,
    'show_landmarks': True,          # Show MediaPipe landmarks
    'display_scale': 1.0,           # Window scale factor
    
    # ============= MODEL-SPECIFIC SETTINGS =============
    'model_type': 'cnn_transformer',  # For logging/debugging
    'expected_inference_time_ms': 40, # Expected inference time (LSTM: 25ms)
}

# ============= CNN-TRANSFORMER SPECIFIC PARAMETERS =============
CNN_TRANSFORMER_CONFIG = {
    # These match the training config - for reference only
    'cnn_filters': [64, 128, 256],
    'num_transformer_layers': 4,
    'num_heads': 8,
    'embed_dim': 128,
    'ff_dim': 256,
}

# ============= CLASSES - MUST MATCH TRAINING EXACTLY! =============
CLASSES = ['HELLO_HI', 'THANKS', 'STOP', 'NO_SIGN']

# ============= VERIFICATION =============
def verify_config():
    """Verify that all paths exist and config is valid"""
    print("\n" + "="*60)
    print("🔍 VERIFYING CNN INFERENCE CONFIGURATION")
    print("="*60)
    
    # Check assets directory
    if ASSETS_DIR.exists():
        print(f"✅ Assets directory: {ASSETS_DIR}")
    else:
        print(f"⚠️ Assets directory not found: {ASSETS_DIR}")
        print(f"   Run: python deploy.py and select CNN-Transformer")
    
    # Check model files
    for name, path in MODEL_PATHS.items():
        if path.exists():
            size = path.stat().st_size / (1024 * 1024)  # MB
            print(f"✅ {name}: {path.name} ({size:.1f} MB)")
        else:
            print(f"⚠️ {name}: {path.name} not found")
    
    # Check MediaPipe models
    mediapipe_files = ['hand_landmarker.task', 'pose_landmarker_full.task', 'face_landmarker.task']
    for file in mediapipe_files:
        model_path = MODELS_DIR / file
        if model_path.exists():
            print(f"✅ MediaPipe: {file}")
        else:
            print(f"⚠️ MediaPipe: {file} not found in {MODELS_DIR}")
    
    # Print configuration
    print("\n📋 CNN-Transformer Inference Settings:")
    print(f"   Confidence Threshold: {INFERENCE_CONFIG['confidence_threshold']:.0%}")
    print(f"   Gap Threshold: {INFERENCE_CONFIG['confidence_gap_threshold']:.0%}")
    print(f"   Smoothing Window: {INFERENCE_CONFIG['smoothing_window']} frames")
    print(f"   Required Consecutive: {INFERENCE_CONFIG['required_consecutive']}")
    print(f"   Frame Skip: {INFERENCE_CONFIG['frame_skip']}")
    print(f"   Classes: {CLASSES}")
    
    print("="*60)
    return True

# Run verification when config is imported
if __name__ != "__main__":
    verify_config()
else:
    # Run full verification when script is executed directly
    verify_config()
    
    print("\n📊 RECOMMENDED ACTIONS:")
    if not ASSETS_DIR.exists():
        print("   1. Train CNN-Transformer model:")
        print("      cd training/CNN && python train_cnn_transformer.py")
    if not all((MODELS_DIR / f).exists() for f in ['hand_landmarker.task']):
        print("   2. Copy MediaPipe models:")
        print("      cp recording/models/*.task inference/models/")
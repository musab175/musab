#!/usr/bin/env python
"""
MAIN TRAINING SCRIPT
Run this to train your LSTM model
"""

import os
import sys
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks
from pathlib import Path

# Add project to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(str(Path(__file__).parent.parent))

from config import MODEL_CONFIG, DATA_CONFIG, CLASSES
from models.lstm_model import build_lstm_model
from data_utils.data_loader import load_npy_data, prepare_training_data

def set_seeds(seed=42):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    tf.random.set_seed(seed)

def train():
    """Main training function"""
    print("="*60)
    print("🚀 SIGN LANGUAGE LSTM TRAINING PIPELINE")
    print("="*60)
    
    set_seeds()


    # 1. Load data - PASS the forced class order!
    print("\n📂 STEP 1: Loading data...")
    X, y = load_npy_data(
        DATA_CONFIG['data_path'],
        MODEL_CONFIG['sequence_length'],
        MODEL_CONFIG['feature_dim'],
        classes=CLASSES  # ← CRITICAL: Pass your class order!
    )
    
    print(f"\nLoaded {len(X)} total sequences")

    if len(X) == 0:
        print("❌ No data loaded! Check your training/data/raw/ folder.")
        return None, None
    
    # 2. Prepare data
    print("\n🔄 STEP 2: Preparing data...")
    X_train, X_val, y_train, y_val, scaler, label_encoder = prepare_training_data(
        X, y, DATA_CONFIG, CLASSES
    )
    
    print(f"\nTraining set: {X_train.shape[0]} sequences")
    print(f"Validation set: {X_val.shape[0]} sequences")
    
    # 3. Save preprocessors
    print("\n💾 STEP 3: Saving preprocessors...")
    with open(DATA_CONFIG['scaler_save_path'], 'wb') as f:
        pickle.dump(scaler, f)
    print(f"   Scaler saved to {DATA_CONFIG['scaler_save_path']}")
    
    with open(DATA_CONFIG['label_encoder_path'], 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"   Label encoder saved to {DATA_CONFIG['label_encoder_path']}")
    print(f"   ✅ Class order: {list(label_encoder.classes_)}")

    # 4. Build model
    print("\n🏗️ STEP 4: Building model...")
    model = build_lstm_model(MODEL_CONFIG)
    model.summary()
    
    # 5. Setup callbacks
    print("\n⚙️ STEP 5: Setting up callbacks...")
    # IMPORTANT: Convert Path to string for ModelCheckpoint
    model_save_path = str(DATA_CONFIG['model_save_path'])  # ← Convert here!
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=MODEL_CONFIG['early_stopping_patience'],
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        callbacks.TensorBoard(
            log_dir='./logs',
            histogram_freq=1
        )
    ]
    
    # 6. Train
    print("\n🎯 STEP 6: Training model...")
    print("-"*50)
    
    history = model.fit(
        X_train, y_train,
        batch_size=MODEL_CONFIG['batch_size'],
        epochs=MODEL_CONFIG['epochs'],
        validation_data=(X_val, y_val),
        callbacks=callbacks_list,
        verbose=1
    )
    
    # 7. Final evaluation
    print("\n📊 STEP 7: Final evaluation...")
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"   Validation accuracy: {val_accuracy:.4f}")
    print(f"   Validation loss: {val_loss:.4f}")
    
    # 8. Save final model (already saved by checkpoint)
    print(f"\n✅ Training complete!")
    print(f"   Model saved to: {DATA_CONFIG['model_save_path']}")
    print(f"   Scaler saved to: {DATA_CONFIG['scaler_save_path']}")
    print(f"   Label encoder saved to: {DATA_CONFIG['label_encoder_path']}")
    print("="*60)
    
    return model, history

if __name__ == "__main__":
    model, history = train()
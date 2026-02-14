#!/usr/bin/env python
"""
Train CNN-Transformer Model - COMPLETE FIXED VERSION
"""

import os
import sys
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks
from pathlib import Path
import shutil

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from config_cnn_transformer import MODEL_CONFIG, DATA_CONFIG, CLASSES
from models.cnn_transformer_model import build_cnn_transformer_model
from data_utils.data_loader import load_npy_data, prepare_training_data

def set_seeds(seed=42):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)

def compute_class_weights(y_train, classes):
    """Compute balanced class weights"""
    from sklearn.utils.class_weight import compute_class_weight
    
    y_integers = np.argmax(y_train, axis=1)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_integers),
        y=y_integers
    )
    return {i: class_weights[i] for i in range(len(class_weights))}

def cleanup_old_files():
    """Remove old model files and logs"""
    print("\n🧹 Cleaning up old files...")
    
    # Remove old model file
    model_path = DATA_CONFIG['model_save_path']
    if os.path.exists(model_path):
        os.remove(model_path)
        print(f"   ✅ Removed existing model: {model_path}")
    
    # Clean TensorBoard logs
    log_dir = './logs'
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
        print(f"   ✅ Removed existing logs: {log_dir}")
    
    os.makedirs(log_dir, exist_ok=True)

def train():
    """Main training function"""
    print("="*70)
    print("🚀 CNN-TRANSFORMER TRAINING (FIXED VERSION)")
    print("="*70)
    print(f"   Save path: {DATA_CONFIG['model_save_path']}")
    print("="*70)
    
    set_seeds()
    
    # ============= CLEANUP =============
    cleanup_old_files()
    
    # ============= VERIFY DATA =============
    print("\n📂 Checking data path...")
    data_path = DATA_CONFIG['data_path']
    
    if not os.path.exists(data_path):
        print(f"❌ Data path not found: {data_path}")
        return None, None
    
    # List available classes
    print("\n📁 Available class folders:")
    for class_name in CLASSES:
        class_dir = os.path.join(data_path, class_name)
        if os.path.exists(class_dir):
            npy_files = list(Path(class_dir).glob("*.npy"))
            print(f"   {class_name}: {len(npy_files)} files")
        else:
            print(f"   {class_name}: folder not found!")
    
    # ============= LOAD DATA =============
    print("\n📂 Loading data...")
    X, y = load_npy_data(
        data_path,
        MODEL_CONFIG['sequence_length'],
        MODEL_CONFIG['feature_dim'],
        classes=CLASSES
    )
    
    print(f"\n   Loaded {len(X)} total sequences")
    
    if len(X) == 0:
        print("❌ No data loaded!")
        return None, None
    
    # ============= PREPARE DATA =============
    print("\n🔄 Preparing data...")
    X_train, X_val, y_train, y_val, scaler, label_encoder = prepare_training_data(
        X, y, DATA_CONFIG, CLASSES
    )
    
    # ============= CREATE SAVED DIRECTORY =============
    os.makedirs(os.path.dirname(DATA_CONFIG['scaler_save_path']), exist_ok=True)
    
    # Save scaler parameters
    scaler_params = {
        'mean': scaler.mean_.tolist(),  # Convert to list for safe serialization
        'scale': scaler.scale_.tolist(),
        'var': scaler.var_.tolist(),
        'n_samples_seen': int(scaler.n_samples_seen_)
    }
    
    with open(DATA_CONFIG['scaler_save_path'], 'wb') as f:
        pickle.dump(scaler_params, f)
    print(f"   ✅ Scaler saved")
    
    # Save label encoder
    with open(DATA_CONFIG['label_encoder_path'], 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"   ✅ Label encoder saved")
    
    # ============= COMPUTE CLASS WEIGHTS =============
    class_weight_dict = compute_class_weights(y_train, CLASSES)
    print(f"\n⚖️ Class weights: {class_weight_dict}")
    
    # ============= BUILD MODEL =============
    print("\n🏗️ Building CNN-Transformer model...")
    model = build_cnn_transformer_model(MODEL_CONFIG)
    model.summary()
    
    # ============= CALLBACKS =============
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
            patience=8,
            min_lr=1e-7,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            DATA_CONFIG['model_save_path'],
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            save_format='keras'
        ),
        callbacks.TensorBoard(log_dir='./logs')
    ]
    
    # ============= TRAIN =============
    print("\n🎯 Training...")
    history = model.fit(
        X_train, y_train,
        batch_size=MODEL_CONFIG['batch_size'],
        epochs=MODEL_CONFIG['epochs'],
        validation_data=(X_val, y_val),
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
        verbose=1
    )
    
    # ============= EVALUATE =============
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n✅ Validation accuracy: {val_accuracy:.4f}")
    
    return model, history

if __name__ == "__main__":
    model, history = train()
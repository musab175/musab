"""
Data loading utilities - Training only
FIXED: Properly handles augmentation shapes
"""

import numpy as np
import os
import glob
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pickle


def load_npy_data(data_path, expected_sequence_length=30, expected_feature_dim=318, classes=None):
    """
    Load .npy files from class folders.
    """
    X = []
    y = []
    
    if classes is None:
        raise ValueError("❌ 'classes' parameter is required!")
    
    print(f"\n📋 Loading classes in order: {classes}")
    
    for class_name in classes:
        class_path = os.path.join(data_path, class_name)
        
        if not os.path.exists(class_path):
            print(f"⚠️ Warning: Class folder '{class_name}' not found")
            continue
            
        npy_files = glob.glob(os.path.join(class_path, "*.npy"))
        print(f"   {class_name}: {len(npy_files)} sequences")
        
        for npy_file in tqdm(npy_files, desc=f"   Loading {class_name}", leave=False):
            try:
                sequence = np.load(npy_file)
                if sequence.shape == (expected_sequence_length, expected_feature_dim):
                    X.append(sequence)
                    y.append(class_name)
            except Exception as e:
                print(f"      Error: {e}")
    
    return np.array(X), np.array(y)


def prepare_training_data(X, y, config, classes):
    """
    Prepare training data with proper augmentation.
    FIXED: Fixed shape mismatch in train_test_split
    """
    from .augmentation import augment_dataset
    
    print("\n" + "="*60)
    print("🔧 PREPARING TRAINING DATA")
    print("="*60)
    
    # ============= STEP 1: Create class mapping =============
    print("\n📋 Step 1: Creating class mapping...")
    class_to_idx = {class_name: idx for idx, class_name in enumerate(classes)}
    y_indices = np.array([class_to_idx[label] for label in y])
    y_categorical = np.eye(len(classes))[y_indices]
    
    # Create LabelEncoder for later use
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(classes)
    
    print(f"   ✓ Class order: {list(label_encoder.classes_)}")
    
    # Print class distribution
    unique, counts = np.unique(y_indices, return_counts=True)
    print("\n📊 Class distribution:")
    for idx, count in zip(unique, counts):
        print(f"   {classes[idx]}: {count} sequences")
    
    # ============= STEP 2: Data Augmentation =============
    print("\n🔄 Step 2: Augmenting data...")
    if config['augment']['enabled']:
        X_aug, y_aug = augment_dataset(
            X, y_categorical, 
            config['augment'],
            multiplier=config['augment']['multiplier']
        )
        X = X_aug
        y_categorical = y_aug
        # Update y_indices for stratification
        y_indices = np.argmax(y_categorical, axis=1)
        print(f"   ✓ Final dataset: {len(X)} sequences")
    else:
        print("   ⏭️ Augmentation disabled")
    
    # ============= STEP 3: Feature Scaling =============
    print("\n📐 Step 3: Scaling features...")
    n_samples, seq_len, n_features = X.shape
    X_reshaped = X.reshape(-1, n_features)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_reshaped)
    X_scaled = X_scaled.reshape(n_samples, seq_len, n_features)
    
    # ============= FIX: CREATE DIRECTORY BEFORE SAVING =============
    import os
    
    # Get the directory path from config
    scaler_path = config['scaler_save_path']
    scaler_dir = os.path.dirname(scaler_path)
    
    # Create directory if it doesn't exist
    if scaler_dir and not os.path.exists(scaler_dir):
        os.makedirs(scaler_dir, exist_ok=True)
        print(f"   📁 Created directory: {scaler_dir}")

    # ============= FIX: Save as DICTIONARY, not the object! =============
    scaler_params = {
        'mean': scaler.mean_,
        'scale': scaler.scale_,
        'var': scaler.var_,
        'n_samples_seen': scaler.n_samples_seen_
    }
    
    with open('scaler_path', 'wb') as f:
        pickle.dump(scaler_params, f)  # ✅ Save dictionary, NOT the scaler object!
    
    print(f"   ✅ Scaler parameters saved to {scaler_path}")
    
    
    # ============= STEP 4: Train/Validation Split =============
    print("\n✂️ Step 4: Splitting data...")
    
    # VERIFY SHAPES BEFORE SPLIT
    print(f"   X shape before split: {X_scaled.shape}")
    print(f"   y shape before split: {y_categorical.shape}")
    print(f"   y_indices shape: {y_indices.shape}")
    
    # CRITICAL: Check that X and y have same number of samples
    assert X_scaled.shape[0] == y_categorical.shape[0], \
           f"Shape mismatch! X: {X_scaled.shape[0]}, y: {y_categorical.shape[0]}"
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y_categorical, 
        test_size=0.2, 
        random_state=42,
        stratify=y_indices if len(np.unique(y_indices)) > 1 else None
    )
    
    print(f"   ✓ Training set: {X_train.shape[0]} sequences")
    print(f"   ✓ Validation set: {X_val.shape[0]} sequences")
    print("="*60)
    
    return X_train, X_val, y_train, y_val, scaler, label_encoder
"""
Data augmentation for landmark sequences
FIXED: Properly handles both X and y augmentation
"""

import numpy as np

def add_noise(sequence, noise_factor=0.01):
    """Add Gaussian noise to landmarks"""
    noise = np.random.normal(0, noise_factor, sequence.shape)
    return sequence + noise

def rotate_landmarks(sequence, max_angle=5):
    """Rotate landmarks in 2D plane"""
    theta = np.radians(np.random.uniform(-max_angle, max_angle))
    rotation_matrix = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    
    rotated = sequence.copy()
    for i in range(sequence.shape[0]):
        frame = rotated[i].reshape(-1, 3)
        rotated[i] = (frame @ rotation_matrix.T).flatten()
    
    return rotated

def scale_landmarks(sequence, max_scale=0.05):
    """Scale landmarks uniformly"""
    scale = np.random.uniform(1 - max_scale, 1 + max_scale)
    return sequence * scale

def time_warp(sequence, max_warp=0.1):
    """Subtle temporal distortion"""
    seq_len = sequence.shape[0]
    warp = np.random.uniform(-max_warp, max_warp, seq_len)
    return sequence * (1 + warp[:, np.newaxis])

def augment_sequence(sequence, config):
    """Apply random augmentations to a single sequence"""
    augmented = sequence.copy()
    
    if np.random.random() > 0.5:
        augmented = add_noise(augmented, config['noise_factor'])
    if np.random.random() > 0.5:
        augmented = rotate_landmarks(augmented, config['rotate_range'])
    if np.random.random() > 0.5:
        augmented = scale_landmarks(augmented, config['scale_range'])
    if np.random.random() > 0.7:
        augmented = time_warp(augmented, config['time_warp'])
    
    return augmented

def augment_dataset(X, y, config, multiplier=3):
    """
    Generate augmented versions of the dataset.
    FIXED: Properly augments BOTH X and y together!
    
    Args:
        X: numpy array of shape (n_samples, seq_len, n_features)
        y: numpy array of shape (n_samples, n_classes) - one-hot encoded
        config: augmentation config dictionary
        multiplier: how many augmented copies to generate per original
    
    Returns:
        X_aug: augmented features
        y_aug: corresponding labels (same as original)
    """
    X_aug = []
    y_aug = []
    
    print(f"   Original X shape: {X.shape}")
    print(f"   Original y shape: {y.shape}")
    
    for i in range(len(X)):
        sequence = X[i]
        label = y[i]
        
        # Keep original
        X_aug.append(sequence)
        y_aug.append(label)
        
        # Generate augmented versions
        for _ in range(multiplier):
            aug_seq = augment_sequence(sequence, config)
            X_aug.append(aug_seq)
            y_aug.append(label)  # Same label for augmented version!
    
    X_aug = np.array(X_aug)
    y_aug = np.array(y_aug)
    
    print(f"   Augmented X shape: {X_aug.shape}")
    print(f"   Augmented y shape: {y_aug.shape}")
    print(f"   ✓ X and y have same number of samples: {len(X_aug)} == {len(y_aug)}")
    
    return X_aug, y_aug
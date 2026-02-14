#!/usr/bin/env python
"""
Augment minority classes to fix imbalance
"""

import numpy as np
import os
from pathlib import Path
import shutil

def augment_class(class_name, target_count=200):
    """Augment a specific class to reach target count"""
    
    data_dir = Path("data/raw") / class_name
    if not data_dir.exists():
        print(f"❌ Class {class_name} not found")
        return
    
    # Get existing files
    npy_files = list(data_dir.glob("*.npy"))
    current_count = len(npy_files)
    
    if current_count >= target_count:
        print(f"✅ {class_name} already has {current_count} samples")
        return
    
    print(f"\n📊 Augmenting {class_name} from {current_count} to {target_count}")
    
    # Load all existing sequences
    sequences = []
    for npy_file in npy_files:
        sequences.append(np.load(npy_file))
    
    # Augment until we reach target
    needed = target_count - current_count
    augmented = 0
    
    while augmented < needed:
        for seq in sequences:
            if augmented >= needed:
                break
            
            # Create augmented version
            aug_seq = seq + np.random.normal(0, 0.01, seq.shape)
            
            # Save with new name
            new_num = current_count + augmented + 1
            new_path = data_dir / f"{new_num}.npy"
            np.save(new_path, aug_seq)
            augmented += 1
            
            print(f"   Created {new_path.name}", end='\r')
    
    print(f"\n✅ Added {augmented} augmented sequences to {class_name}")

def main():
    """Main function"""
    print("="*60)
    print("🔄 AUGMENT MINORITY CLASSES")
    print("="*60)
    
    # Check current distribution
    from check_data_balance import check_data_balance
    counts = check_data_balance("data/raw")
    
    if not counts:
        return
    
    # Find classes with low samples
    target = max(counts.values())  # Target = size of largest class
    
    print(f"\n🎯 Target samples per class: {target}")
    
    for class_name, count in counts.items():
        if count < target * 0.8:  # If less than 80% of max
            print(f"\n⚠️  {class_name} has only {count} samples")
            response = input(f"   Augment {class_name} to {target}? (y/n): ")
            if response.lower() == 'y':
                augment_class(class_name, target)
    
    print("\n" + "="*60)
    print("✅ Augmentation complete!")
    print("="*60)

if __name__ == "__main__":
    main()
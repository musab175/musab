#!/usr/bin/env python
"""
Check class distribution in training data
"""

import os
import numpy as np
from pathlib import Path
import sys

def check_data_balance(data_path="data/raw"):
    """Check number of samples per class"""
    
    print("="*60)
    print("📊 TRAINING DATA BALANCE CHECK")
    print("="*60)
    
    data_dir = Path(data_path)
    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        return
    
    class_counts = {}
    total = 0
    
    for class_dir in data_dir.iterdir():
        if class_dir.is_dir():
            npy_files = list(class_dir.glob("*.npy"))
            count = len(npy_files)
            class_counts[class_dir.name] = count
            total += count
            
            print(f"\n📁 {class_dir.name}:")
            print(f"   📄 {count} sequences")
            
            # Check first few files for shape
            if npy_files:
                sample = np.load(npy_files[0])
                print(f"   📐 Shape: {sample.shape}")
    
    print("\n" + "="*60)
    print("📊 CLASS DISTRIBUTION:")
    print("="*60)
    
    for class_name, count in class_counts.items():
        percentage = (count / total) * 100 if total > 0 else 0
        bar = "█" * int(percentage / 5) + "░" * (20 - int(percentage / 5))
        print(f"{class_name:10} {count:4d} ({percentage:5.1f}%) {bar}")
    
    print("="*60)
    
    # Check for imbalance
    if class_counts:
        max_count = max(class_counts.values())
        min_count = min(class_counts.values())
        ratio = max_count / min_count if min_count > 0 else float('inf')
        
        print(f"\n📈 Max samples: {max_count}")
        print(f"📉 Min samples: {min_count}")
        print(f"⚖️  Imbalance ratio: {ratio:.1f}:1")
        
        if ratio > 2:
            print("⚠️  WARNING: Significant class imbalance detected!")
            print("   This explains why some signs aren't detected.")
        else:
            print("✅ Class distribution is balanced.")
    
    return class_counts

def check_sequence_quality(data_path="data/raw", class_name="THANKS"):
    """Check quality of recordings for a specific class"""
    
    print(f"\n🔍 Checking quality of {class_name} recordings...")
    
    class_dir = Path(data_path) / class_name
    if not class_dir.exists():
        print(f"❌ Class {class_name} not found")
        return
    
    npy_files = list(class_dir.glob("*.npy"))
    
    if not npy_files:
        print(f"❌ No recordings found for {class_name}")
        return
    
    print(f"📄 Found {len(npy_files)} recordings")
    
    # Check variance in recordings
    variances = []
    for npy_file in npy_files[:10]:  # Check first 10
        data = np.load(npy_file)
        variance = np.var(data)
        variances.append(variance)
        print(f"   {npy_file.name}: variance = {variance:.4f}")
    
    avg_variance = np.mean(variances)
    print(f"\n📊 Average variance: {avg_variance:.4f}")
    
    if avg_variance < 0.01:
        print("⚠️  Low variance - recordings might be too similar!")
        print("   Try recording with more variation in movement.")
    
    return variances

if __name__ == "__main__":
    # Check main data folder
    counts = check_data_balance("data/raw")
    
    # If THANKS has low samples, check quality
    if counts and counts.get('THANKS', 0) < 50:
        print("\n" + "="*60)
        print("🔍 DETAILED CHECK FOR THANKS")
        print("="*60)
        check_sequence_quality("data/raw", "THANKS")
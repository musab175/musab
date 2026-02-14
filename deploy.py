#!/usr/bin/env python
"""
DEPLOYMENT SCRIPT - Deploy models to their respective inference folders
Supports both LSTM and CNN-Transformer models in separate directories
"""

import os
import shutil
import sys
from pathlib import Path

def deploy_lstm():
    """Deploy LSTM model to inference/LSTM/assets/"""
    print("\n" + "="*60)
    print("🔵 DEPLOYING LSTM MODEL")
    print("="*60)
    
    # Source: training_LSTM/saved/
    training_saved = Path("training/LSTM/saved")
    
    # Destination: inference/lstm/assets/
    inference_assets = Path("inference/LSTM/assets")
    
    # Check if source exists
    if not training_saved.exists():
        print(f"❌ LSTM training folder not found: {training_saved}")
        print("   Please train LSTM model first:")
        print("   cd training/LSTM && python train.py")
        return False
    
    # Create destination folder
    os.makedirs(inference_assets, exist_ok=True)
    print(f"📁 Destination: {inference_assets}")
    
    # Files to copy for LSTM
    files_to_copy = [
        ("lstm_model.h5", "📦 LSTM Model"),
        ("scaler.pkl", "📊 Scaler"),
        ("label_encoder.pkl", "🏷️ Label encoder"),
    ]
    
    # Copy each file
    success = True
    for filename, description in files_to_copy:
        src = training_saved / filename
        dst = inference_assets / filename
        
        if src.exists():
            shutil.copy2(src, dst)
            print(f"✅ {description}: Copied {filename}")
        else:
            print(f"❌ {description}: {filename} not found in {training_saved}")
            success = False
    
    if success:
        print(f"\n✅ LSTM model successfully deployed!")
        print(f"   Location: {inference_assets}")
        print(f"\n   To run LSTM inference:")
        print(f"   cd inference/LSTM")
        print(f"   python run.py")
    
    return success

def deploy_cnn_transformer():
    """Deploy CNN-Transformer model to inference/cnn/assets/"""
    print("\n" + "="*60)
    print("🟢 DEPLOYING CNN-TRANSFORMER MODEL")
    print("="*60)
    
    # Source: training_cnn/saved/
    training_saved = Path("training/CNN/saved")
    
    # Destination: inference/cnn/assets/
    inference_assets = Path("inference/CNN/assets")
    
    # Check if source exists
    if not training_saved.exists():
        print(f"❌ CNN-Transformer training folder not found: {training_saved}")
        print("   Please train CNN-Transformer model first:")
        print("   cd training/CNN && python train_cnn_transformer.py")
        return False
    
    # Create destination folder
    os.makedirs(inference_assets, exist_ok=True)
    print(f"📁 Destination: {inference_assets}")
    
    # Files to copy for CNN-Transformer
    files_to_copy = [
        ("cnn_transformer_model.keras", "📦 CNN-Transformer Model"),
        ("scaler.pkl", "📊 Scaler"),
        ("label_encoder.pkl", "🏷️ Label encoder"),
    ]
    
    # Copy each file
    success = True
    for filename, description in files_to_copy:
        src = training_saved / filename
        dst = inference_assets / filename
        
        if src.exists():
            shutil.copy2(src, dst)
            print(f"✅ {description}: Copied {filename}")
        else:
            print(f"❌ {description}: {filename} not found in {training_saved}")
            success = False
    
    if success:
        print(f"\n✅ CNN-Transformer model successfully deployed!")
        print(f"   Location: {inference_assets}")
        print(f"\n   To run CNN-Transformer inference:")
        print(f"   cd inference/CNN")
        print(f"   python run.py")
    
    return success

def deploy_all():
    """Deploy both models"""
    print("="*70)
    print("🚀 DEPLOYING ALL MODELS")
    print("="*70)
    
    lstm_success = deploy_lstm()
    cnn_success = deploy_cnn_transformer()
    
    print("\n" + "="*70)
    print("📋 DEPLOYMENT SUMMARY")
    print("="*70)
    
    if lstm_success:
        print("✅ LSTM: Successfully deployed")
    else:
        print("❌ LSTM: Failed - Train model first")
    
    if cnn_success:
        print("✅ CNN-Transformer: Successfully deployed")
    else:
        print("❌ CNN-Transformer: Failed - Train model first")
    
    print("="*70)

def main():
    """Main menu"""
    print("="*60)
    print("🚀 MODEL DEPLOYMENT TOOL")
    print("="*60)
    print("\nSelect model to deploy:")
    print("  1. 🔵 LSTM Model only")
    print("  2. 🟢 CNN-Transformer Model only")
    print("  3. 📋 Deploy both models")
    print("  4. ❌ Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        deploy_lstm()
    elif choice == '2':
        deploy_cnn_transformer()
    elif choice == '3':
        deploy_all()
    elif choice == '4':
        print("\n👋 Exiting...")
    else:
        print("\n❌ Invalid choice")
        main()

if __name__ == "__main__":
    main()
#!/usr/bin/env python
"""
SETUP SEPARATE TRAINING ENVIRONMENTS for LSTM and CNN-Transformer
Run this ONCE to create both isolated environments
"""

import os
import sys
import subprocess
import venv
from pathlib import Path

def create_venv(path):
    """Create virtual environment at specified path"""
    print(f"📦 Creating venv at: {path}")
    venv.create(path, with_pip=True)
    return path

def install_requirements(venv_path, requirements_file, env_name):
    """Install requirements in virtual environment"""
    print(f"\n🔧 Installing {env_name} dependencies...")
    
    # Determine pip path based on OS
    if sys.platform == "win32":
        pip_path = venv_path / "Scripts" / "pip.exe"
        python_path = venv_path / "Scripts" / "python.exe"
    else:
        pip_path = venv_path / "bin" / "pip"
        python_path = venv_path / "bin" / "python"
    
    # Upgrade pip
    print(f"   Upgrading pip...")
    subprocess.run([str(python_path), "-m", "pip", "install", "--upgrade", "pip"], 
                  capture_output=True)
    
    # Install requirements
    print(f"   Installing packages from {requirements_file.name}...")
    result = subprocess.run([str(pip_path), "install", "-r", str(requirements_file)],
                          capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"   ✅ {env_name} dependencies installed successfully")
    else:
        print(f"   ❌ Error installing {env_name} dependencies:")
        print(result.stderr)
    
    return result.returncode == 0

def setup_lstm_env():
    """Setup LSTM training environment (TF 2.13.0)"""
    print("\n" + "="*70)
    print("🔵 Setting up LSTM TRAINING Environment")
    print("="*70)
    
    base_dir = Path("training/LSTM")
    venv_path = base_dir / "venv"
    requirements_file = base_dir / "requirements.txt"
    
    # Create requirements file
    requirements_content = """tensorflow==2.13.0
scikit-learn==1.3.0
numpy==1.24.3
tqdm==4.66.1
opencv-python-headless==4.8.1.78
matplotlib==3.7.2
pandas==2.0.3
protobuf==3.20.3
"""
    with open(requirements_file, 'w') as f:
        f.write(requirements_content)
    print(f"📝 Created {requirements_file}")
    
    # Create necessary directories
    os.makedirs(base_dir / "saved", exist_ok=True)
    os.makedirs(base_dir / "logs", exist_ok=True)
    
    # Create venv and install
    create_venv(venv_path)
    return install_requirements(venv_path, requirements_file, "LSTM")

def setup_cnn_env():
    """Setup CNN-Transformer training environment (TF 2.15.0)"""
    print("\n" + "="*70)
    print("🟢 Setting up CNN-TRANSFORMER TRAINING Environment")
    print("="*70)
    
    base_dir = Path("training/CNN")
    venv_path = base_dir / "venv"
    requirements_file = base_dir / "requirements_cnn.txt"
    
    # Create requirements file
    requirements_content = """tensorflow==2.15.0
scikit-learn==1.4.0
numpy==1.24.3
tqdm==4.66.1
opencv-python-headless==4.9.0.80
matplotlib==3.8.2
pandas==2.1.4
protobuf==4.25.0
"""
    with open(requirements_file, 'w') as f:
        f.write(requirements_content)
    print(f"📝 Created {requirements_file}")
    
    # Create necessary directories
    os.makedirs(base_dir / "saved", exist_ok=True)
    os.makedirs(base_dir / "logs", exist_ok=True)
    
    # Create venv and install
    create_venv(venv_path)
    return install_requirements(venv_path, requirements_file, "CNN-Transformer")

def setup_shared_data():
    """Setup shared data directory with symlink"""
    print("\n" + "="*70)
    print("📁 Setting up shared data directory")
    print("="*70)
    
    # Create data directory
    data_dir = Path("data/raw")
    os.makedirs(data_dir, exist_ok=True)
    print(f"📁 Created shared data directory: {data_dir.absolute()}")
    
    # Create symlinks in training folders
    for training_dir in ["training/LSTM", "training/CNN"]:
        target_dir = Path(training_dir) / "data" / "raw"
        os.makedirs(target_dir.parent, exist_ok=True)
        
        # Remove existing directory or symlink
        if target_dir.exists():
            if target_dir.is_symlink():
                target_dir.unlink()
            else:
                import shutil
                shutil.rmtree(target_dir)
        
        # Create symlink
        try:
            if sys.platform == "win32":
                # Windows requires admin for symlinks, use directory junction instead
                subprocess.run(['mklink', '/J', str(target_dir), str(data_dir.absolute())], 
                             shell=True, capture_output=True)
                print(f"🔗 Created junction: {target_dir} → {data_dir.absolute()}")
            else:
                os.symlink(data_dir.absolute(), target_dir, target_is_directory=True)
                print(f"🔗 Created symlink: {target_dir} → {data_dir.absolute()}")
        except Exception as e:
            print(f"   Could not create symlink: {e}")
            print(f"   Please manually copy data to {target_dir}")

def main():
    print("="*80)
    print("🔧 TRAINING ENVIRONMENTS SETUP")
    print("="*80)
    print("\nThis script will create TWO SEPARATE virtual environments:")
    print("\n  1. 🔵 training/LSTM/venv/ - TensorFlow 2.13.0")
    print("  2. 🟢 training/CNN/venv/  - TensorFlow 2.15.0")
    print("\n⚠️  These environments CANNOT be combined - they use")
    print("   incompatible versions of TensorFlow and protobuf!")
    
    response = input("\nContinue? (y/n): ").strip().lower()
    
    if response != 'y':
        print("\n👋 Setup cancelled")
        return
    
    # Setup environments
    lstm_success = setup_lstm_env()
    cnn_success = setup_cnn_env()
    
    # Setup shared data
    setup_shared_data()
    
    # Summary
    print("\n" + "="*80)
    print("📋 SETUP SUMMARY")
    print("="*80)
    
    if lstm_success:
        print("\n✅ LSTM Training Environment: READY")
        print("   Location: training/LSTM/venv/")
        print("   Activate:")
        if sys.platform == "win32":
            print("      training\LSTM\\venv\\Scripts\\activate")
        else:
            print("      source training/LSTM/venv/bin/activate")
        print("   Train:")
        print("      cd training\LSTM")
        print("      python train.py")
    else:
        print("\n❌ LSTM Training Environment: FAILED")
    
    if cnn_success:
        print("\n✅ CNN-Transformer Training Environment: READY")
        print("   Location: training/CNN/venv/")
        print("   Activate:")
        if sys.platform == "win32":
            print("      training\CNN\\venv\\Scripts\\activate")
        else:
            print("      source training/CNN/venv/bin/activate")
        print("   Train:")
        print("      cd training\CNN")
        print("      python train_cnn_transformer.py")
    else:
        print("\n❌ CNN-Transformer Training Environment: FAILED")
    
    print("\n" + "="*80)
    print("📁 SHARED DATA:")
    print(f"   Location: data/raw/")
    print("   Place your .npy files in this folder with class subdirectories:")
    print("      data/raw/HELLO_HI/")
    print("      data/raw/THANKS/")
    print("      data/raw/STOP/")
    print("      data/raw/NO_SIGN/")
    print("="*80)

if __name__ == "__main__":
    main()
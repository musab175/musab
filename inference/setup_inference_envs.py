#!/usr/bin/env python
"""
Setup separate virtual environments for LSTM and CNN inference
Run this once to create both environments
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

def install_requirements(venv_path, requirements_file):
    """Install requirements in virtual environment"""
    print(f"   Installing requirements from: {requirements_file}")
    
    # Determine pip path based on OS
    if sys.platform == "win32":
        pip_path = venv_path / "Scripts" / "pip.exe"
        python_path = venv_path / "Scripts" / "python.exe"
    else:
        pip_path = venv_path / "bin" / "pip"
        python_path = venv_path / "bin" / "python"
    
    # Upgrade pip
    subprocess.run([str(python_path), "-m", "pip", "install", "--upgrade", "pip"], 
                  capture_output=True)
    
    # Install requirements
    result = subprocess.run([str(pip_path), "install", "-r", requirements_file],
                          capture_output=True, text=True)
    
    if result.returncode == 0:
        print("   ✅ Requirements installed successfully")
    else:
        print(f"   ❌ Error: {result.stderr}")
    
    return result.returncode == 0

def setup_lstm_env():
    """Setup LSTM inference environment"""
    print("\n" + "="*60)
    print("🔵 Setting up LSTM Inference Environment")
    print("="*60)
    
    base_dir = Path(__file__).parent / "inference" / "lstm"
    venv_path = base_dir / "venv"
    requirements_file = base_dir / "requirements.txt"
    
    # Create requirements file if it doesn't exist
    if not requirements_file.exists():
        with open(requirements_file, 'w') as f:
            f.write("""tensorflow==2.13.0
mediapipe==0.10.11
opencv-python==4.8.1.78
numpy==1.24.3
pyttsx3==2.90
scikit-learn==1.3.0
""")
    
    # Create venv
    create_venv(venv_path)
    
    # Install requirements
    return install_requirements(venv_path, requirements_file)

def setup_cnn_env():
    """Setup CNN-Transformer inference environment"""
    print("\n" + "="*60)
    print("🟢 Setting up CNN-Transformer Inference Environment")
    print("="*60)
    
    base_dir = Path(__file__).parent / "inference" / "cnn"
    venv_path = base_dir / "venv"
    requirements_file = base_dir / "requirements.txt"
    
    # Create requirements file if it doesn't exist
    if not requirements_file.exists():
        with open(requirements_file, 'w') as f:
            f.write("""tensorflow==2.15.0
mediapipe==0.10.14
opencv-python==4.9.0.80
numpy==1.24.3
pyttsx3==2.90
scikit-learn==1.4.0
""")
    
    # Create venv
    create_venv(venv_path)
    
    # Install requirements
    return install_requirements(venv_path, requirements_file)

def main():
    print("="*70)
    print("🔧 INFERENCE ENVIRONMENT SETUP")
    print("="*70)
    print("\nThis script will create separate virtual environments")
    print("for LSTM and CNN-Transformer inference.")
    print("\n📦 Each environment will have its own dependencies:")
    print("   🔵 LSTM: TensorFlow 2.13.0, MediaPipe 0.10.11")
    print("   🟢 CNN:  TensorFlow 2.15.0, MediaPipe 0.10.14")
    
    response = input("\nContinue? (y/n): ").strip().lower()
    
    if response != 'y':
        print("\n👋 Setup cancelled")
        return
    
    # Create inference directories if they don't exist
    os.makedirs("inference/lstm/assets", exist_ok=True)
    os.makedirs("inference/cnn/assets", exist_ok=True)
    os.makedirs("inference/modules", exist_ok=True)
    os.makedirs("inference/models", exist_ok=True)
    
    # Setup environments
    lstm_success = setup_lstm_env()
    cnn_success = setup_cnn_env()
    
    # Summary
    print("\n" + "="*70)
    print("📋 SETUP SUMMARY")
    print("="*70)
    
    if lstm_success:
        print("✅ LSTM environment: Ready")
        print("   Activate: cd inference/lstm")
        if sys.platform == "win32":
            print("            venv\\Scripts\\activate")
        else:
            print("            source venv/bin/activate")
    else:
        print("❌ LSTM environment: Failed")
    
    if cnn_success:
        print("\n✅ CNN-Transformer environment: Ready")
        print("   Activate: cd inference/cnn")
        if sys.platform == "win32":
            print("            venv\\Scripts\\activate")
        else:
            print("            source venv/bin/activate")
    else:
        print("\n❌ CNN-Transformer environment: Failed")
    
    print("="*70)

if __name__ == "__main__":
    main()
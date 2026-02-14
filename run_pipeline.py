#!/usr/bin/env python
"""
COMPLETE SIGN LANGUAGE PIPELINE
1. Record data
2. Copy to training
3. Train model
4. Deploy to inference
"""

import os
import sys
import subprocess
from pathlib import Path

def run_pipeline():
    print("="*70)
    print("🚀 SIGN LANGUAGE COMPLETE PIPELINE")
    print("="*70)
    
    steps = [
        ("📹 Step 1: Recording", "recording", "record.py"),
        ("📋 Step 2: Copy Data", ".", "copy_recording_to_training.py"),
        ("🏋️ Step 3: Training", "training", "train.py"),
        ("🚀 Step 4: Deploy", ".", "deploy.py"),
    ]
    
    for step_name, folder, script in steps:
        print(f"\n{step_name}...")
        print("-" * 50)
        
        # Run the script
        result = subprocess.run(
            [sys.executable, script],
            cwd=folder if folder != "." else None,
            capture_output=False
        )
        
        if result.returncode != 0:
            print(f"\n❌ Failed at: {step_name}")
            return False
    
    print("\n" + "="*70)
    print("✅ PIPELINE COMPLETE!")
    print("="*70)
    print("\n🎯 Your model is now ready for inference!")
    print("\n   Run: cd inference && python run.py")
    print("="*70)
    
    return True

if __name__ == "__main__":
    run_pipeline()
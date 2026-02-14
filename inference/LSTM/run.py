#!/usr/bin/env python
"""
SIGN LANGUAGE INFERENCE - TASK API VERSION
FIXED: Stable predictions, no flickering, proper cooldown
"""

import os
import sys
import cv2
import numpy as np
import time
import pickle
import tensorflow as tf
from pathlib import Path
from collections import deque

# Add project to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import INFERENCE_CONFIG, CLASSES
from modules.feature_extractor import FeatureExtractor
from modules.sequence_buffer import SequenceBuffer
from modules.confidence_filter import ConfidenceFilter
from modules.tts_engine import TTSEngine

class SignLanguageInference:
    def __init__(self):
        print("="*60)
        print("🎥 SIGN LANGUAGE INFERENCE - STABLE VERSION")
        print("="*60)
        
        # ============= LOAD TRAINED MODEL =============
        print("\n📦 Loading trained LSTM model...")
        model_path = Path(__file__).parent / "assets" / "lstm_model.h5"
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        self.model = tf.keras.models.load_model(str(model_path))
        print(f"   ✅ Model loaded from: {model_path}")
        
        # Warm-up inference
        dummy_input = np.zeros((1, 30, 318))
        self.model.predict_on_batch(dummy_input)
        print("   ✅ Model warm-up complete")
        
        # ============= LOAD SCALER =============
        print("\n📊 Loading scaler...")
        scaler_path = Path(__file__).parent / "assets" / "scaler.pkl"
        if not scaler_path.exists():
            raise FileNotFoundError(f"Scaler not found at {scaler_path}")
        
        with open(scaler_path, 'rb') as f:
            scaler_data = pickle.load(f)
        
        # Handle both formats
        if hasattr(scaler_data, 'mean_'):
            self.scaler_mean = scaler_data.mean_
            self.scaler_scale = scaler_data.scale_
            print("   ✅ Loaded StandardScaler object")
        elif isinstance(scaler_data, dict):
            self.scaler_mean = scaler_data['mean']
            self.scaler_scale = scaler_data['scale']
            print("   ✅ Loaded scaler parameters dictionary")
        else:
            raise TypeError(f"Unknown scaler format: {type(scaler_data)}")
        
        print(f"   ✅ Mean shape: {self.scaler_mean.shape}")
        print(f"   ✅ Scale shape: {self.scaler_scale.shape}")
        
        # ============= LOAD LABEL ENCODER =============
        print("\n🏷️ Loading label encoder...")
        encoder_path = Path(__file__).parent / "assets" / "label_encoder.pkl"
        if not encoder_path.exists():
            raise FileNotFoundError(f"Label encoder not found at {encoder_path}")
        
        with open(encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        print(f"   ✅ Label encoder loaded")
        print(f"   ✅ Classes: {list(self.label_encoder.classes_)}")
        
        # ============= INITIALIZE TASK API EXTRACTOR =============
        print("\n🔧 Initializing Task API Feature Extractor...")
        
        # Look for MediaPipe models
        model_dirs = [
            Path(__file__).parent / "models",
            Path(__file__).parent.parent / "recording" / "models",
        ]
        
        models_dir = None
        for dir_path in model_dirs:
            if dir_path.exists():
                models_dir = str(dir_path)
                print(f"   ✅ Found MediaPipe models at: {models_dir}")
                break
        
        if models_dir is None:
            models_dir = str(Path(__file__).parent / "models")
            print(f"   ⚠️ Using default models directory: {models_dir}")
        
        self.extractor = FeatureExtractor(models_dir=models_dir)
        
        # ============= INITIALIZE OTHER MODULES =============
        print("\n🔧 Initializing processing modules...")
        self.buffer = SequenceBuffer(INFERENCE_CONFIG)
        
        # FIXED: Use updated confidence filter with better thresholds
        self.filter = ConfidenceFilter(INFERENCE_CONFIG, CLASSES)
        
        self.tts = TTSEngine()
        print("   ✅ All modules initialized")
        
        # ============= PERFORMANCE TRACKING =============
        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        self.inference_times = []
        
        # FIXED: Separate display label and speech label
        self.display_label = "NO_SIGN"
        self.display_confidence = 0.0
        
        print("\n" + "="*60)
        print("✅ SYSTEM READY!")
        print("="*60)
        print(f"🎯 Classes: {CLASSES}")
        print("\n🎮 Controls:")
        print("   'q' - Quit")
        print("   'r' - Reset filter")
        print("="*60)
    
    def preprocess(self, sequence):
        """Apply scaling using loaded parameters"""
        if sequence is None:
            return None
        
        n_samples, seq_len, n_features = sequence.shape
        seq_reshaped = sequence.reshape(-1, n_features)
        seq_scaled = (seq_reshaped - self.scaler_mean) / self.scaler_scale
        return seq_scaled.reshape(n_samples, seq_len, n_features)
    
    def run(self):
        """Main inference loop - FIXED for stable predictions"""
        print("\n🎥 Starting webcam...")
        
        # Initialize camera
        cap = cv2.VideoCapture(INFERENCE_CONFIG['camera_id'])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, INFERENCE_CONFIG['frame_width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, INFERENCE_CONFIG['frame_height'])
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print("✅ Webcam started. Press 'q' to quit")
        
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                continue
            
            self.frame_count += 1
            
            # ============= FRAME SKIPPING =============
            if self.frame_count % INFERENCE_CONFIG['frame_skip'] != 0:
                # Still show frame with current prediction
                self._draw_ui(frame)
                cv2.imshow('Sign Language Recognition', frame)
                if self._handle_key(cv2.waitKey(1) & 0xFF):
                    break
                continue
            
            # ============= PROCESS FRAME =============
            t_start = time.time()
            
            # Extract landmarks with Task API
            try:
                landmarks, _ = self.extractor.extract(frame)
            except Exception as e:
                print(f"⚠️ Extraction error: {e}")
                continue
            
            # Add to buffer
            self.buffer.add(landmarks)
            
            # Predict when buffer full
            if self.buffer.is_ready():
                # Get and preprocess sequence
                sequence = self.buffer.get()
                sequence = self.preprocess(sequence)
                
                if sequence is not None:
                    # Run inference
                    predictions = self.model.predict_on_batch(sequence)[0]
                    
                    # Apply confidence filter
                    should_speak, label, confidence = self.filter.update(predictions)
                    
                    # FIXED: Always update display label from filter's current state
                    self.display_label = self.filter.current_label
                    self.display_confidence = self.filter.current_confidence
                    
                    # Speak if valid
                    if should_speak:
                        self.tts.speak(label)
                        print(f"🗣️ {label} ({confidence:.2%})")
            
            # Calculate inference time
            inference_time = (time.time() - t_start) * 1000
            self.inference_times.append(inference_time)
            
            # Update FPS every 30 frames
            if self.frame_count % 30 == 0:
                self.fps = 30 / (time.time() - self.fps_time)
                self.fps_time = time.time()
            
            # ============= DRAW UI =============
            self._draw_ui(frame, inference_time)
            cv2.imshow('Sign Language Recognition', frame)
            
            # ============= HANDLE KEYS =============
            key = cv2.waitKey(1) & 0xFF
            if self._handle_key(key):
                break
        
        # ============= CLEANUP =============
        cap.release()
        cv2.destroyAllWindows()
        self.extractor.close()
        self.tts.close()
        
        # Performance summary
        if self.inference_times:
            avg_time = np.mean(self.inference_times[-100:])
            print("\n" + "="*60)
            print("📊 PERFORMANCE SUMMARY")
            print("="*60)
            print(f"   Average inference time: {avg_time:.1f}ms")
            print(f"   Average FPS: {self.fps:.1f}")
            print(f"   Total frames processed: {self.frame_count}")
            print("="*60)
    
    def _draw_ui(self, frame, inference_time=None):
        """Draw UI elements - FIXED: Stable display"""
        h, w = frame.shape[:2]
        
        # Top black bar
        cv2.rectangle(frame, (0, 0), (w, 100), (0, 0, 0), -1)
        
        # FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 35),
                   cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
        
        # Inference time
        if inference_time:
            cv2.putText(frame, f"Inf: {inference_time:.0f}ms", (20, 70),
                       cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 255), 1)
        
        # FIXED: Stable prediction display - always show current filter state
        if self.display_label != 'NO_SIGN' and self.display_confidence > 0.5:
            # Draw background for better visibility
            pred_text = f"{self.display_label}"
            conf_text = f"{self.display_confidence:.1%}"
            
            # Main prediction (large)
            text_size = cv2.getTextSize(pred_text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 3)[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(frame, pred_text, (text_x, 50),
                       cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 0), 3)
            
            # Confidence (smaller)
            conf_size = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
            conf_x = (w - conf_size[0]) // 2
            cv2.putText(frame, conf_text, (conf_x, 85),
                       cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 0), 2)
        else:
            # Show "No sign detected" when nothing is recognized
            cv2.putText(frame, "No sign detected", (w//2 - 120, 50),
                       cv2.FONT_HERSHEY_DUPLEX, 0.8, (100, 100, 100), 2)
        
        # Buffer status
        cv2.putText(frame, f"Buffer: {self.buffer.length()}/30", (w - 200, 35),
                   cv2.FONT_HERSHEY_DUPLEX, 0.5, (200, 200, 200), 1)
        
        # FIXED: Show filter status
        status = "Stable" if self.filter.consecutive_predictions >= self.filter.required_consecutive else "Detecting..."
        cv2.putText(frame, status, (w - 200, 70),
                   cv2.FONT_HERSHEY_DUPLEX, 0.4, (0, 255, 0) if "Stable" in status else (255, 255, 0), 1)
    
    def _handle_key(self, key):
        """Handle keyboard input - FIXED: No double triggers"""
        if key == ord('q'):
            return True
        elif key == ord('r'):
            self.filter.reset()
            self.display_label = "NO_SIGN"
            self.display_confidence = 0.0
            # Small delay to prevent multiple resets
            time.sleep(0.3)
        return False

def main():
    try:
        app = SignLanguageInference()
        app.run()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
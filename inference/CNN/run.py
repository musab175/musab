#!/usr/bin/env python
"""
CNN-TRANSFORMER INFERENCE - FIXED VERSION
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
from tensorflow.keras import layers

# ============= CUSTOM LAYER DEFINITION =============
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
    
    def call(self, inputs, training=None):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'embed_dim': int(self.embed_dim),
            'num_heads': int(self.num_heads),
            'ff_dim': int(self.ff_dim),
            'rate': float(self.rate),
        })
        return config

# ============= PATH SETUP =============
sys.path.append(str(Path(__file__).parent.parent))

from config import INFERENCE_CONFIG, MODEL_PATHS, CLASSES, CNN_TRANSFORMER_CONFIG
from modules.feature_extractor import FeatureExtractor
from modules.sequence_buffer import SequenceBuffer
from modules.confidence_filter import ConfidenceFilter
from modules.tts_engine import TTSEngine

class CNNTransformerInference:
    def __init__(self):
        print("="*70)
        print("🟢 CNN-TRANSFORMER INFERENCE ENGINE")
        print("="*70)
        
        # ============= CHECK IF MODEL EXISTS =============
        model_path = MODEL_PATHS['model']
        if not model_path.exists():
            print(f"\n❌ Model not found at: {model_path}")
            print("\n📋 FIX STEPS:")
            print("   1. Train the model first:")
            print("      cd training/CNN")
            print("      python train_cnn_transformer.py")
            print("   2. Deploy the model:")
            print("      cd ../..")
            print("      python deploy.py")
            print("      Choose CNN-Transformer option")
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        # ============= LOAD MODEL =============
        print(f"\n📦 Loading model from: {model_path}")
        try:
            self.model = tf.keras.models.load_model(
                str(model_path),
                custom_objects={'TransformerBlock': TransformerBlock}
            )
            print("   ✅ Model loaded successfully")
        except Exception as e:
            print(f"   ❌ Error loading model: {e}")
            raise
        
        # ============= LOAD SCALER =============
        print("\n📊 Loading scaler...")
        scaler_path = MODEL_PATHS['scaler']
        with open(scaler_path, 'rb') as f:
            scaler_data = pickle.load(f)
        
        if isinstance(scaler_data, dict):
            self.scaler_mean = np.array(scaler_data['mean'])
            self.scaler_scale = np.array(scaler_data['scale'])
            print("   ✅ Loaded scaler parameters")
        else:
            self.scaler_mean = scaler_data.mean_
            self.scaler_scale = scaler_data.scale_
            print("   ✅ Loaded scaler object")
        
        # ============= LOAD LABEL ENCODER =============
        print("\n🏷️ Loading label encoder...")
        with open(MODEL_PATHS['label_encoder'], 'rb') as f:
            self.label_encoder = pickle.load(f)
        print(f"   ✅ Classes: {list(self.label_encoder.classes_)}")
        
        # ============= INITIALIZE MODULES =============
        print("\n🔧 Initializing modules...")
        models_dir = Path(__file__).parent.parent / "models"
        self.extractor = FeatureExtractor(models_dir=str(models_dir))
        self.buffer = SequenceBuffer(INFERENCE_CONFIG)
        self.filter = ConfidenceFilter(INFERENCE_CONFIG, CLASSES)
        self.tts = TTSEngine()
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        self.inference_times = deque(maxlen=100)
        self.display_label = "NO_SIGN"
        self.display_confidence = 0.0
        
        print("\n✅ System ready!")
        print("="*70)
    
    def preprocess(self, sequence):
        """Apply scaling"""
        n_samples, seq_len, n_features = sequence.shape
        seq_reshaped = sequence.reshape(-1, n_features)
        seq_scaled = (seq_reshaped - self.scaler_mean) / self.scaler_scale
        return seq_scaled.reshape(n_samples, seq_len, n_features)
    
    def run(self):
        """Main loop"""
        cap = cv2.VideoCapture(0)
        print("\n🎥 Webcam started. Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            self.frame_count += 1
            
            # Frame skipping
            if self.frame_count % INFERENCE_CONFIG['frame_skip'] != 0:
                self._draw_ui(frame)
                cv2.imshow('CNN-Transformer', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Process
            t_start = time.time()
            landmarks, _ = self.extractor.extract(frame)
            self.buffer.add(landmarks)
            
            if self.buffer.is_ready():
                sequence = self.buffer.get()
                sequence = self.preprocess(sequence)
                predictions = self.model.predict_on_batch(sequence)[0]
                probs = dict(zip(CLASSES, predictions))
                print(f"Raw: {probs}")

                should_speak, label, confidence = self.filter.update(predictions)
                self.display_label = self.filter.current_label
                self.display_confidence = self.filter.current_confidence
                
                if should_speak:
                    self.tts.speak(label)
                    print(f"🗣️ {label} ({confidence:.2%})")
            
            # Performance
            inference_time = (time.time() - t_start) * 1000
            self.inference_times.append(inference_time)
            
            if self.frame_count % 30 == 0:
                self.fps = 30 / (time.time() - self.fps_time)
                self.fps_time = time.time()
            
            self._draw_ui(frame, inference_time)
            cv2.imshow('CNN-Transformer', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        self.extractor.close()
        self.tts.close()
        
        if self.inference_times:
            avg_time = np.mean(self.inference_times)
            print(f"\n📊 Avg inference time: {avg_time:.1f}ms, FPS: {self.fps:.1f}")
    
    def _draw_ui(self, frame, inference_time=None):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 35),
                   cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
        
        if self.display_label != 'NO_SIGN':
            text = f"{self.display_label} ({self.display_confidence:.1%})"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(frame, text, (text_x, 50),
                       cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 0), 2)

def main():
    try:
        app = CNNTransformerInference()
        app.run()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
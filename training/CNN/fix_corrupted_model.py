#!/usr/bin/env python
"""
Emergency fix for corrupted CNN-Transformer model
Run this ONCE to repair the model file
"""

import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import pickle
from pathlib import Path

# Define the transformer block (must match training)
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

def fix_model():
    print("="*60)
    print("🔧 EMERGENCY MODEL FIX")
    print("="*60)
    
    # Paths
    model_path = Path("training/CNN/saved/cnn_transformer_model.keras")
    fixed_model_path = Path("training/CNN/saved/cnn_transformer_model_fixed.keras")
    
    if not model_path.exists():
        print(f"❌ Model not found at {model_path}")
        return
    
    print(f"\n📁 Found model: {model_path}")
    print(f"   Size: {model_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    try:
        # Try to load with custom objects
        print("\n🔄 Attempting to load corrupted model...")
        model = tf.keras.models.load_model(
            str(model_path),
            custom_objects={'TransformerBlock': TransformerBlock},
            compile=False
        )
        print("✅ Model loaded successfully!")
        
        # Save in the new format
        print("\n💾 Saving fixed model...")
        model.save(str(fixed_model_path), save_format='keras')
        print(f"✅ Fixed model saved to: {fixed_model_path}")
        
        # Replace old with new
        print("\n🔄 Replacing old model...")
        model_path.unlink()  # Delete old
        fixed_model_path.rename(model_path)  # Rename fixed to original
        print("✅ Model replaced successfully!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

def fix_all_assets():
    """Fix scaler and label encoder too"""
    print("\n" + "="*60)
    print("📦 Checking other assets...")
    print("="*60)
    
    # Fix scaler if needed
    scaler_path = Path("training/CNN/saved/scaler.pkl")
    if scaler_path.exists():
        try:
            with open(scaler_path, 'rb') as f:
                scaler_data = pickle.load(f)
            
            # Check if scaler needs fixing
            if hasattr(scaler_data, 'mean_'):
                # Convert to dictionary format
                fixed_scaler = {
                    'mean': scaler_data.mean_.tolist(),
                    'scale': scaler_data.scale_.tolist(),
                    'var': scaler_data.var_.tolist(),
                    'n_samples_seen': int(scaler_data.n_samples_seen_)
                }
                
                # Save fixed version
                with open(scaler_path, 'wb') as f:
                    pickle.dump(fixed_scaler, f)
                print("✅ Scaler fixed")
        except:
            print("⚠️ Scaler might need attention")
    
    # Fix label encoder
    encoder_path = Path("training/CNN/saved/label_encoder.pkl")
    if encoder_path.exists():
        print("✅ Label encoder exists")
    
    print("\n" + "="*60)
    print("🚀 NEXT STEPS:")
    print("   1. Run: python deploy.py")
    print("   2. Choose CNN-Transformer option")
    print("   3. Run inference")
    print("="*60)

if __name__ == "__main__":
    fix_model()
    fix_all_assets()
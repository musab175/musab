import os
import tensorflow as tf
from pathlib import Path

model_path = Path("saved/cnn_transformer_model.keras")

print(f"Checking model at: {model_path.absolute()}")
print(f"File exists: {model_path.exists()}")
if model_path.exists():
    print(f"File size: {model_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"Last modified: {model_path.stat().st_mtime}")
    
    # Try to load with custom objects
    from tensorflow.keras import layers
    import numpy as np
    
    class TransformerBlock(layers.Layer):
        def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
            super().__init__(**kwargs)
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
    
    try:
        print("\nAttempting to load model...")
        model = tf.keras.models.load_model(
            str(model_path),
            custom_objects={'TransformerBlock': TransformerBlock}
        )
        print("✅ Model loaded successfully!")
        print(f"Model type: {type(model)}")
        print(f"Model layers: {len(model.layers)}")
    except Exception as e:
        print(f"❌ Failed to load: {e}")
        import traceback
        traceback.print_exc()
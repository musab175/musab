"""
CNN-Transformer Model for Sign Language Recognition
Combines:
- CNN layers for spatial feature extraction
- Transformer encoder for temporal relationships
- Global attention mechanism
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np

def positional_encoding(sequence_length, d_model):
    """
    Create positional encoding for transformer
    """
    angles = np.arange(sequence_length)[:, np.newaxis] / np.power(
        10000, (2 * (np.arange(d_model)[np.newaxis, :] // 2)) / np.float32(d_model)
    )
    
    # Apply sin to even indices, cos to odd indices
    sines = np.sin(angles[:, 0::2])
    cosines = np.cos(angles[:, 1::2])
    
    positional_enc = np.zeros((sequence_length, d_model))
    positional_enc[:, 0::2] = sines
    positional_enc[:, 1::2] = cosines
    
    return tf.cast(positional_enc[np.newaxis, ...], dtype=tf.float32)

class TransformerBlock(layers.Layer):
    """
    Transformer encoder block with multi-head self-attention
    """
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential(
            [layers.Dense(ff_dim, activation="relu"), 
             layers.Dense(embed_dim),]
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
        
    def call(self, inputs, training):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

class CNNTransformerModel:
    """
    CNN + Transformer model for sign language recognition
    Architecture:
    1. CNN layers for spatial feature extraction
    2. Positional encoding
    3. Transformer encoder layers
    4. Global pooling
    5. Classification head
    """
    
    def __init__(self, config):
        self.config = config
        self.model = None
        
    def build_model(self):
        """Build the CNN-Transformer model"""
        
        # ============= INPUT =============
        inputs = layers.Input(
            shape=(self.config['sequence_length'], self.config['feature_dim']),
            name='input_sequence'
        )
        
        # ============= CNN FEATURE EXTRACTION =============
        # Reshape for 1D CNN
        x = inputs
        
        # CNN Block 1
        x = layers.Conv1D(
            filters=self.config['cnn_filters'][0],
            kernel_size=3,
            padding='same',
            activation='relu',
            name='conv1d_1'
        )(x)
        x = layers.BatchNormalization(name='bn_1')(x)
        x = layers.MaxPooling1D(pool_size=2, padding='same', name='maxpool_1')(x)
        x = layers.Dropout(self.config['dropout_rate'], name='dropout_1')(x)
        
        # CNN Block 2
        x = layers.Conv1D(
            filters=self.config['cnn_filters'][1],
            kernel_size=3,
            padding='same',
            activation='relu',
            name='conv1d_2'
        )(x)
        x = layers.BatchNormalization(name='bn_2')(x)
        x = layers.MaxPooling1D(pool_size=2, padding='same', name='maxpool_2')(x)
        x = layers.Dropout(self.config['dropout_rate'], name='dropout_2')(x)
        
        # CNN Block 3
        x = layers.Conv1D(
            filters=self.config['cnn_filters'][2],
            kernel_size=3,
            padding='same',
            activation='relu',
            name='conv1d_3'
        )(x)
        x = layers.BatchNormalization(name='bn_3')(x)
        x = layers.Dropout(self.config['dropout_rate'], name='dropout_3')(x)
        
        # ============= PROJECT TO EMBEDDING DIMENSION =============
        x = layers.Dense(
            self.config['embed_dim'],
            activation='relu',
            name='projection'
        )(x)
        
        # ============= POSITIONAL ENCODING =============
        seq_len = int(x.shape[1]) # Convert to int explicitly
        pos_encoding = positional_encoding(seq_len, self.config['embed_dim'])
        x = x + pos_encoding # Direct addition, no Add layer
        
        # ============= TRANSFORMER ENCODER LAYERS =============
        for i in range(self.config['num_transformer_layers']):
            x = TransformerBlock(
                embed_dim=self.config['embed_dim'],
                num_heads=self.config['num_heads'],
                ff_dim=self.config['ff_dim'],
                rate=self.config['transformer_dropout'],
                #name=f'transformer_block_{i+1}'
            )(x, training=True)  # Always training=True during training
        
        # ============= GLOBAL AVERAGE POOLING =============
        x = layers.GlobalAveragePooling1D(name='global_avg_pool')(x)
        x = layers.Dropout(self.config['dropout_rate'], name='dropout_pool')(x)
        
        # ============= CLASSIFICATION HEAD =============
        # Dense layer 1
        x = layers.Dense(
            self.config['dense_units'][0],
            activation='relu',
            name='dense_1'
        )(x)
        x = layers.BatchNormalization(name='bn_dense_1')(x)
        x = layers.Dropout(self.config['dropout_rate'], name='dropout_dense_1')(x)
        
        # Dense layer 2
        x = layers.Dense(
            self.config['dense_units'][1],
            activation='relu',
            name='dense_2'
        )(x)
        x = layers.BatchNormalization(name='bn_dense_2')(x)
        x = layers.Dropout(self.config['dropout_rate'], name='dropout_dense_2')(x)
        
        # ============= OUTPUT =============
        outputs = layers.Dense(
            self.config['num_classes'],
            activation='softmax',
            name='output'
        )(x)
        
        # ============= CREATE MODEL =============
        model = Model(inputs=inputs, outputs=outputs, name='CNN_Transformer')
        
        # Compile model
        optimizer = keras.optimizers.Adam(
            learning_rate=self.config['learning_rate'],
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def summary(self):
        """Print model summary"""
        if self.model is None:
            self.build_model()
        self.model.summary()
        
    def get_model(self):
        """Get the built model"""
        if self.model is None:
            self.build_model()
        return self.model
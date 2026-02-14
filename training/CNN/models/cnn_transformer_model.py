"""
CNN-Transformer Model - FINAL FIXED VERSION
No Add layer, direct addition used.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

class TransformerBlock(layers.Layer):
    """Transformer encoder block"""
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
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


def positional_encoding(seq_len, d_model):
    """Create positional encoding as a tensor (no layer involved)"""
    angles = np.arange(seq_len)[:, np.newaxis] / np.power(
        10000, (2 * (np.arange(d_model)[np.newaxis, :] // 2)) / np.float32(d_model)
    )
    sines = np.sin(angles[:, 0::2])
    cosines = np.cos(angles[:, 1::2])
    pos_enc = np.zeros((seq_len, d_model))
    pos_enc[:, 0::2] = sines
    pos_enc[:, 1::2] = cosines
    return tf.cast(pos_enc[np.newaxis, ...], dtype=tf.float32)


def build_cnn_transformer_model(config):
    inputs = layers.Input(shape=(config['sequence_length'], config['feature_dim']))

    # CNN blocks
    x = layers.Conv1D(config['cnn_filters'][0], 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding='same')(x)
    x = layers.Dropout(config['dropout_rate'])(x)

    x = layers.Conv1D(config['cnn_filters'][1], 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding='same')(x)
    x = layers.Dropout(config['dropout_rate'])(x)

    x = layers.Conv1D(config['cnn_filters'][2], 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config['dropout_rate'])(x)

    # Project to embedding dimension
    x = layers.Dense(config['embed_dim'], activation='relu')(x)

    # Positional encoding – direct addition (NO Add layer!)
    seq_len = tf.shape(x)[1]  # dynamic shape
    pos_enc = positional_encoding(config['sequence_length'], config['embed_dim'])
    # If seq_len might be less than original length (due to pooling), slice pos_enc
    pos_enc = pos_enc[:, :seq_len, :]  # slice to match actual length
    x = x + pos_enc  # direct addition – no layer needed

    # Transformer blocks
    for _ in range(config['num_transformer_layers']):
        x = TransformerBlock(
            config['embed_dim'],
            config['num_heads'],
            config['ff_dim'],
            config['transformer_dropout']
        )(x, training=True)

    # Global pooling and classification head
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(config['dropout_rate'])(x)
    x = layers.Dense(config['dense_units'][0], activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config['dropout_rate'])(x)
    x = layers.Dense(config['dense_units'][1], activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config['dropout_rate'])(x)
    outputs = layers.Dense(config['num_classes'], activation='softmax')(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['learning_rate']),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
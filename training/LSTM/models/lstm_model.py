"""
LSTM Model Architecture - Training Version
Only used during training, NOT imported by inference
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_lstm_model(config):
    """
    Build LSTM model for training.
    Inference uses the saved H5 file, not this code.
    """
    model = keras.Sequential([
        layers.Input(shape=(config['sequence_length'], config['feature_dim'])),
        
        # First LSTM layer
        layers.LSTM(config['lstm_units'][0], 
                   return_sequences=True,
                   dropout=config['dropout_rate'],
                   recurrent_dropout=config['dropout_rate']),
        layers.BatchNormalization(),
        
        # Second LSTM layer
        layers.LSTM(config['lstm_units'][1],
                   return_sequences=False,
                   dropout=config['dropout_rate'],
                   recurrent_dropout=config['dropout_rate']),
        layers.BatchNormalization(),
        layers.Dropout(config['dropout_rate']),
        
        # Dense layers
        layers.Dense(config['dense_units'][0], activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(config['dropout_rate']),
        
        layers.Dense(config['dense_units'][1], activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(config['dropout_rate']),
        
        # Output layer
        layers.Dense(config['num_classes'], activation='softmax')
    ])
    
    optimizer = keras.optimizers.Adam(learning_rate=config['learning_rate'])
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
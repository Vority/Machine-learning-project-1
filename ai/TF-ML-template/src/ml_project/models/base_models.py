"""
Base model class and common model architectures for TensorFlow.
"""

import tensorflow as tf
from abc import ABC, abstractmethod
from typing import Tuple, List, Optional


class BaseModel(ABC):
    """Abstract base class for all models."""
    
    def __init__(self, config: dict):
        self.config = config
        self.model = None
        
    @abstractmethod
    def build_model(self) -> tf.keras.Model:
        """Build and return the model architecture."""
        pass
    
    def compile_model(self, optimizer: str = 'adam', 
                     loss: str = 'sparse_categorical_crossentropy',
                     metrics: List[str] = ['accuracy']):
        """Compile the model with specified optimizer, loss, and metrics."""
        if self.model is None:
            raise ValueError("Model must be built before compilation")
            
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
    
    def summary(self):
        """Print model summary."""
        if self.model:
            return self.model.summary()
        else:
            print("Model not built yet")


class SimpleNeuralNetwork(BaseModel):
    """Simple fully connected neural network."""
    
    def build_model(self) -> tf.keras.Model:
        """Build a simple dense neural network."""
        model = tf.keras.Sequential()
        
        # Input layer
        input_shape = self.config.get('input_shape', [784])
        
        # Hidden layers
        hidden_layers = self.config.get('hidden_layers', [128, 64])
        activation = self.config.get('activation', 'relu')
        dropout_rate = self.config.get('dropout_rate', 0.2)
        
        for i, units in enumerate(hidden_layers):
            if i == 0:
                model.add(tf.keras.layers.Dense(
                    units, 
                    activation=activation, 
                    input_shape=input_shape,
                    name=f'dense_{i+1}'
                ))
            else:
                model.add(tf.keras.layers.Dense(
                    units, 
                    activation=activation,
                    name=f'dense_{i+1}'
                ))
            
            # Add dropout
            if dropout_rate > 0:
                model.add(tf.keras.layers.Dropout(dropout_rate, name=f'dropout_{i+1}'))
        
        # Output layer
        num_classes = self.config.get('num_classes', 10)
        output_activation = self.config.get('output_activation', 'softmax')
        
        model.add(tf.keras.layers.Dense(
            num_classes, 
            activation=output_activation,
            name='output'
        ))
        
        self.model = model
        return model


class ConvolutionalNN(BaseModel):
    """Convolutional Neural Network for image classification."""
    
    def build_model(self) -> tf.keras.Model:
        """Build a CNN model."""
        model = tf.keras.Sequential()
        
        # Input shape for images (height, width, channels)
        input_shape = self.config.get('input_shape', [28, 28, 1])
        
        # Convolutional layers
        conv_layers = self.config.get('conv_layers', [
            {'filters': 32, 'kernel_size': 3, 'activation': 'relu'},
            {'filters': 64, 'kernel_size': 3, 'activation': 'relu'},
            {'filters': 64, 'kernel_size': 3, 'activation': 'relu'}
        ])
        
        for i, layer_config in enumerate(conv_layers):
            if i == 0:
                model.add(tf.keras.layers.Conv2D(
                    filters=layer_config['filters'],
                    kernel_size=layer_config['kernel_size'],
                    activation=layer_config['activation'],
                    input_shape=input_shape,
                    name=f'conv2d_{i+1}'
                ))
            else:
                model.add(tf.keras.layers.Conv2D(
                    filters=layer_config['filters'],
                    kernel_size=layer_config['kernel_size'],
                    activation=layer_config['activation'],
                    name=f'conv2d_{i+1}'
                ))
            
            # Add pooling after each conv layer
            model.add(tf.keras.layers.MaxPooling2D(
                pool_size=(2, 2),
                name=f'maxpool_{i+1}'
            ))
        
        # Flatten for dense layers
        model.add(tf.keras.layers.Flatten(name='flatten'))
        
        # Dense layers
        hidden_layers = self.config.get('hidden_layers', [64])
        dropout_rate = self.config.get('dropout_rate', 0.5)
        
        for i, units in enumerate(hidden_layers):
            model.add(tf.keras.layers.Dense(
                units, 
                activation='relu',
                name=f'dense_{i+1}'
            ))
            if dropout_rate > 0:
                model.add(tf.keras.layers.Dropout(dropout_rate))
        
        # Output layer
        num_classes = self.config.get('num_classes', 10)
        model.add(tf.keras.layers.Dense(
            num_classes, 
            activation='softmax',
            name='output'
        ))
        
        self.model = model
        return model


def create_model(model_type: str, config: dict) -> BaseModel:
    """Factory function to create models based on type."""
    model_classes = {
        'simple': SimpleNeuralNetwork,
        'dense': SimpleNeuralNetwork,
        'cnn': ConvolutionalNN,
        'conv': ConvolutionalNN
    }
    
    if model_type not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(model_classes.keys())}")
    
    return model_classes[model_type](config)
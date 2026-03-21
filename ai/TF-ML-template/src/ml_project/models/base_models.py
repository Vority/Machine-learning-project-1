"""
Base model class and common model architectures for PyTorch.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Tuple, List, Optional, Dict, Any


class BaseModel(nn.Module, ABC):
    """Abstract base class for all models."""
    
    def __init__(self, config: Dict[str, Any]):
        super(BaseModel, self).__init__()
        self.config = config
        
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        pass
    
    def get_optimizer(self, optimizer_name: str = 'adam', 
                     learning_rate: float = 0.001, **kwargs) -> torch.optim.Optimizer:
        """Get optimizer for the model."""
        if optimizer_name.lower() == 'adam':
            return optim.Adam(self.parameters(), lr=learning_rate, **kwargs)
        elif optimizer_name.lower() == 'sgd':
            return optim.SGD(self.parameters(), lr=learning_rate, **kwargs)
        elif optimizer_name.lower() == 'adamw':
            return optim.AdamW(self.parameters(), lr=learning_rate, **kwargs)
        else:
            raise ValueError(f"Optimizer '{optimizer_name}' not supported")
    
    def count_parameters(self) -> Tuple[int, int]:
        """Count total and trainable parameters."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params
    
    def summary(self):
        """Print model summary."""
        total_params, trainable_params = self.count_parameters()
        print(f"Model: {self.__class__.__name__}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Model architecture:\n{self}")


class SimpleNeuralNetwork(BaseModel):
    """Simple fully connected neural network."""
    
    def __init__(self, config: Dict[str, Any]):
        super(SimpleNeuralNetwork, self).__init__(config)
        
        # Get configuration
        input_size = config.get('input_size', 784)
        hidden_sizes = config.get('hidden_sizes', [128, 64])
        output_size = config.get('output_size', 10)
        dropout_rate = config.get('dropout_rate', 0.5)
        
        # Build layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        # Create the sequential model
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        # Flatten input if needed (for image data)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)


class ConvolutionalNN(BaseModel):
    """Convolutional Neural Network for image classification."""
    
    def __init__(self, config: Dict[str, Any]):
        super(ConvolutionalNN, self).__init__(config)
        
        # Get configuration
        in_channels = config.get('in_channels', 1)
        num_classes = config.get('num_classes', 10)
        
        # Convolutional layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Calculate the size after conv layers (assuming 28x28 input)
        # After 3 MaxPool2d layers with stride 2: 28 -> 14 -> 7 -> 3
        conv_output_size = 64 * 3 * 3  # 64 channels, 3x3 spatial size
        
        # Fully connected layers
        hidden_size = config.get('hidden_size', 64)
        dropout_rate = config.get('dropout_rate', 0.5)
        
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CNN."""
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# Utility functions for creating models
def create_model(model_type: str, config: Dict[str, Any]) -> BaseModel:
    """Factory function to create different model types."""
    if model_type.lower() == 'simple' or model_type.lower() == 'dense':
        return SimpleNeuralNetwork(config)
    elif model_type.lower() == 'cnn' or model_type.lower() == 'conv':
        return ConvolutionalNN(config)
    else:
        raise ValueError(f"Model type '{model_type}' not supported")


def get_device() -> torch.device:
    """Get the best available device (GPU if available, otherwise CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')  # Apple Silicon GPU
    else:
        return torch.device('cpu')


def set_random_seeds(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    import numpy as np
    import random
    np.random.seed(seed)
    random.seed(seed)


# Example usage and testing
if __name__ == "__main__":
    # Test SimpleNeuralNetwork
    config_simple = {
        'input_size': 784,
        'hidden_sizes': [128, 64],
        'output_size': 10,
        'dropout_rate': 0.5
    }
    
    simple_model = SimpleNeuralNetwork(config_simple)
    simple_model.summary()
    
    # Test ConvolutionalNN
    config_cnn = {
        'in_channels': 1,
        'num_classes': 10,
        'hidden_size': 64,
        'dropout_rate': 0.5
    }
    
    cnn_model = ConvolutionalNN(config_cnn)
    cnn_model.summary()
    
    print("\n✓ Model definitions loaded successfully!")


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
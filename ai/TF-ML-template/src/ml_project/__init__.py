"""
TensorFlow ML Project

A machine learning project template using TensorFlow for learning and experimentation.
This project is designed to be modular, scalable, and easy to understand.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

# Core components
from .data import DataProcessor, DataLoader
from .models import BaseModel
from .training import Trainer
from .utils import setup_logging, load_config

__all__ = [
    "DataProcessor",
    "DataLoader", 
    "BaseModel",
    "Trainer",
    "setup_logging",
    "load_config"
]
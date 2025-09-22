"""
Utility functions for the TensorFlow ML project.
"""

import logging
import yaml
import tensorflow as tf
from pathlib import Path
from typing import Dict, Any


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )
    return logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_gpu():
    """Configure GPU settings for TensorFlow."""
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        try:
            # Enable memory growth
            for device in physical_devices:
                tf.config.experimental.set_memory_growth(device, True)
            print(f"✓ GPU configured: {len(physical_devices)} device(s) found")
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
    else:
        print("No GPU devices found, using CPU")
    return physical_devices


def set_random_seeds(seed: int = 42):
    """Set random seeds for reproducibility."""
    tf.random.set_seed(seed)
    import numpy as np
    np.random.seed(seed)
    import random
    random.seed(seed)


def create_tensorboard_callback(log_dir: str):
    """Create TensorBoard callback for training visualization."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    return tf.keras.callbacks.TensorBoard(
        log_dir=str(log_path),
        histogram_freq=1,
        write_graph=True,
        update_freq='epoch'
    )


def create_checkpoint_callback(checkpoint_dir: str, save_best_only: bool = True):
    """Create model checkpoint callback."""
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    
    return tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path / "model_checkpoint.h5"),
        save_best_only=save_best_only,
        save_weights_only=False,
        monitor='val_loss',
        mode='min',
        verbose=1
    )


def create_early_stopping_callback(patience: int = 10, monitor: str = 'val_loss'):
    """Create early stopping callback."""
    return tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )
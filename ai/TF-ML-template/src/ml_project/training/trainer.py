"""
Training utilities and trainer class for TensorFlow models.
"""

import tensorflow as tf
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List
import logging


class Trainer:
    """Main training class for TensorFlow models."""
    
    def __init__(self, model: tf.keras.Model, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.history = None
        self.logger = logging.getLogger(__name__)
        
    def train(self, 
              x_train: np.ndarray, 
              y_train: np.ndarray,
              x_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              callbacks: Optional[List[tf.keras.callbacks.Callback]] = None) -> tf.keras.callbacks.History:
        """Train the model with given data."""
        
        # Get training configuration
        training_config = self.config.get('training', {})
        batch_size = training_config.get('batch_size', 32)
        epochs = training_config.get('epochs', 10)
        validation_split = training_config.get('validation_split', 0.2)
        shuffle = training_config.get('shuffle', True)
        
        # Prepare validation data
        validation_data = None
        if x_val is not None and y_val is not None:
            validation_data = (x_val, y_val)
            validation_split = 0.0  # Don't split if validation data provided
        
        self.logger.info(f"Starting training for {epochs} epochs...")
        self.logger.info(f"Training samples: {len(x_train)}")
        if validation_data:
            self.logger.info(f"Validation samples: {len(x_val)}")
        
        # Train the model
        self.history = self.model.fit(
            x_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=validation_data,
            validation_split=validation_split,
            shuffle=shuffle,
            callbacks=callbacks or [],
            verbose=1
        )
        
        self.logger.info("Training completed!")
        return self.history
    
    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate the model on test data."""
        self.logger.info("Evaluating model...")
        
        # Get evaluation metrics
        evaluation = self.model.evaluate(x_test, y_test, verbose=0)
        
        # Create results dictionary
        metric_names = self.model.metrics_names
        results = dict(zip(metric_names, evaluation))
        
        self.logger.info("Evaluation results:")
        for metric, value in results.items():
            self.logger.info(f"  {metric}: {value:.4f}")
            
        return results
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Make predictions with the trained model."""
        return self.model.predict(x)
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        save_path = Path(filepath)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(str(save_path))
        self.logger.info(f"Model saved to: {save_path}")
    
    def load_model(self, filepath: str):
        """Load a saved model."""
        self.model = tf.keras.models.load_model(filepath)
        self.logger.info(f"Model loaded from: {filepath}")
        return self.model
    
    def plot_training_history(self):
        """Plot training history if available."""
        if self.history is None:
            self.logger.warning("No training history available to plot")
            return
            
        try:
            import matplotlib.pyplot as plt
            
            # Plot training & validation accuracy
            plt.figure(figsize=(12, 4))
            
            # Accuracy plot
            plt.subplot(1, 2, 1)
            if 'accuracy' in self.history.history:
                plt.plot(self.history.history['accuracy'], label='Training Accuracy')
            if 'val_accuracy' in self.history.history:
                plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
            plt.title('Model Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            
            # Loss plot
            plt.subplot(1, 2, 2)
            plt.plot(self.history.history['loss'], label='Training Loss')
            if 'val_loss' in self.history.history:
                plt.plot(self.history.history['val_loss'], label='Validation Loss')
            plt.title('Model Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            self.logger.warning("Matplotlib not available for plotting")


def prepare_data(x: np.ndarray, y: np.ndarray, 
                validation_split: float = 0.2,
                test_split: float = 0.1,
                shuffle: bool = True,
                random_state: int = 42) -> Tuple[np.ndarray, ...]:
    """
    Split data into train, validation, and test sets.
    
    Returns:
        x_train, x_val, x_test, y_train, y_val, y_test
    """
    
    # Set random seed for reproducibility
    np.random.seed(random_state)
    
    # Shuffle data if requested
    if shuffle:
        indices = np.random.permutation(len(x))
        x = x[indices]
        y = y[indices]
    
    # Calculate split indices
    n_samples = len(x)
    test_idx = int(n_samples * (1 - test_split))
    val_idx = int(test_idx * (1 - validation_split))
    
    # Split the data
    x_train = x[:val_idx]
    x_val = x[val_idx:test_idx]
    x_test = x[test_idx:]
    
    y_train = y[:val_idx]
    y_val = y[val_idx:test_idx]
    y_test = y[test_idx:]
    
    return x_train, x_val, x_test, y_train, y_val, y_test


def normalize_data(x_train: np.ndarray, 
                  x_val: np.ndarray = None, 
                  x_test: np.ndarray = None) -> Tuple[np.ndarray, ...]:
    """
    Normalize data to [0, 1] range based on training data statistics.
    """
    # Calculate normalization parameters from training data
    x_min = x_train.min()
    x_max = x_train.max()
    
    # Normalize training data
    x_train_norm = (x_train - x_min) / (x_max - x_min)
    
    results = [x_train_norm]
    
    # Normalize validation data if provided
    if x_val is not None:
        x_val_norm = (x_val - x_min) / (x_max - x_min)
        results.append(x_val_norm)
    
    # Normalize test data if provided
    if x_test is not None:
        x_test_norm = (x_test - x_min) / (x_max - x_min)
        results.append(x_test_norm)
    
    return tuple(results) if len(results) > 1 else results[0]
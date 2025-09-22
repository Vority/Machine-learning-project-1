#!/usr/bin/env python3
"""
Simple training script example for the TensorFlow ML project.
This script demonstrates how to use the project structure for training.
"""

import sys
import os
from pathlib import Path

# Add src to path so we can import our modules
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / 'src'))

try:
    import tensorflow as tf
    import numpy as np
    from ml_project.models.base_models import create_model
    from ml_project.training.trainer import Trainer, prepare_data, normalize_data
    from ml_project.utils.helpers import (
        load_config, setup_logging, setup_gpu, set_random_seeds,
        create_tensorboard_callback, create_checkpoint_callback, create_early_stopping_callback
    )
except ImportError as e:
    print(f"Import error: {e}")
    print("Please install the required dependencies: pip install -r requirements.txt")
    sys.exit(1)


def load_sample_data():
    """Load sample MNIST data for demonstration."""
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Reshape and normalize
    x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 784).astype('float32') / 255.0
    
    print(f"Training data shape: {x_train.shape}")
    print(f"Test data shape: {x_test.shape}")
    
    return x_train, y_train, x_test, y_test


def main():
    """Main training function."""
    print("🚀 Starting TensorFlow ML Project Training")
    print("=" * 50)
    
    # Setup
    config_path = project_root / 'configs' / 'config.yaml'
    
    # Check if config exists
    if not config_path.exists():
        print(f"❌ Configuration file not found: {config_path}")
        print("Please ensure the config file exists before running training.")
        return
    
    # Load configuration
    config = load_config(str(config_path))
    print("✅ Configuration loaded")
    
    # Setup logging
    log_dir = project_root / 'logs'
    log_dir.mkdir(exist_ok=True)
    logger = setup_logging(
        log_level=config.get('logging', {}).get('level', 'INFO'),
        log_file=str(log_dir / 'training.log')
    )
    
    # Setup reproducibility
    seed = config.get('seed', 42)
    set_random_seeds(seed)
    logger.info(f"Random seed set to: {seed}")
    
    # Setup GPU
    setup_gpu()
    
    # Load and prepare data
    x_train, y_train, x_test, y_test = load_sample_data()
    
    # Split data
    x_train, x_val, x_test, y_train, y_val, y_test = prepare_data(
        x_train, y_train,
        validation_split=config['training']['validation_split'],
        test_split=0.15,
        random_state=seed
    )
    
    logger.info(f"Data split completed:")
    logger.info(f"  Training: {x_train.shape[0]} samples")
    logger.info(f"  Validation: {x_val.shape[0]} samples") 
    logger.info(f"  Test: {x_test.shape[0]} samples")
    
    # Create model
    model_config = config['model']
    model_type = model_config.get('architecture', 'simple')
    
    print(f"📊 Creating {model_type} model...")
    model_wrapper = create_model(model_type, model_config)
    model = model_wrapper.build_model()
    
    # Compile model
    training_config = config['training']
    model_wrapper.compile_model(
        optimizer=training_config['optimizer'],
        loss=training_config['loss'],
        metrics=training_config['metrics']
    )
    
    print("✅ Model compiled")
    print(f"📋 Model summary:")
    model.summary()
    
    # Setup callbacks
    callbacks = []
    
    # TensorBoard
    if config.get('tensorboard', {}).get('enabled', True):
        tb_callback = create_tensorboard_callback(
            str(project_root / 'logs' / 'tensorboard')
        )
        callbacks.append(tb_callback)
        print("✅ TensorBoard callback added")
    
    # Model checkpoints
    checkpoint_callback = create_checkpoint_callback(
        str(project_root / 'models' / 'checkpoints')
    )
    callbacks.append(checkpoint_callback)
    print("✅ Checkpoint callback added")
    
    # Early stopping
    early_stopping_config = training_config.get('early_stopping', {})
    if early_stopping_config.get('enabled', True):
        early_stopping = create_early_stopping_callback(
            patience=early_stopping_config.get('patience', 10),
            monitor=early_stopping_config.get('monitor', 'val_loss')
        )
        callbacks.append(early_stopping)
        print("✅ Early stopping callback added")
    
    # Create trainer and start training
    trainer = Trainer(model, config)
    
    print("🎯 Starting training...")
    history = trainer.train(
        x_train, y_train,
        x_val, y_val,
        callbacks=callbacks
    )
    
    # Evaluate on test set
    print("📊 Evaluating on test set...")
    test_results = trainer.evaluate(x_test, y_test)
    
    # Save the final model
    model_save_path = project_root / 'models' / 'saved_models' / 'final_model'
    trainer.save_model(str(model_save_path))
    
    print("🎉 Training completed successfully!")
    print(f"📈 Final test results: {test_results}")
    print(f"💾 Model saved to: {model_save_path}")
    
    # Plot training history (if matplotlib is available)
    try:
        trainer.plot_training_history()
    except:
        print("📊 Training history plotting skipped (matplotlib not available)")
    
    print("\n💡 Next steps:")
    print("  1. View training progress: tensorboard --logdir=logs/tensorboard")
    print("  2. Load saved model: tf.keras.models.load_model('models/saved_models/final_model')")
    print("  3. Experiment with different configurations in configs/config.yaml")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Simple training script example for the PyTorch ML project.
This script demonstrates how to use the project structure for training.
"""

import sys
import os
from pathlib import Path

# Add src to path so we can import our modules
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / 'src'))

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset, random_split
    import torchvision
    import torchvision.transforms as transforms
    import numpy as np
    from ml_project.models.base_models import create_model, get_device, set_random_seeds
    from ml_project.training.trainer import Trainer, prepare_data_loaders, normalize_data
    from ml_project.utils.helpers import (
        load_config, setup_logging, setup_device_config
    )
except ImportError as e:
    print(f"Import error: {e}")
    print("Please install the required dependencies: pip install -r requirements.txt")
    sys.exit(1)


def load_sample_data(batch_size=64):
    """Load sample MNIST data for demonstration."""
    print("Loading MNIST dataset...")
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST statistics
    ])
    
    # Load MNIST dataset
    train_dataset = torchvision.datasets.MNIST(
        root='data/raw', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='data/raw', train=False, download=True, transform=transform
    )
    
    # Split training into train/validation
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train the model for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(data)
        loss = criterion(outputs, target)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
        
        # Print progress
        if batch_idx % 100 == 0:
            print(f'Batch {batch_idx}/{len(train_loader)}, '
                  f'Loss: {loss.item():.4f}, '
                  f'Acc: {100.*correct/total:.2f}%')
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def validate_epoch(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            loss = criterion(outputs, target)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def main():
    """Main training function."""
    print("Starting PyTorch ML Project Training")
    print("=" * 50)
    
    # Setup device
    device = get_device()
    print(f"Using device: {device}")
    
    # Setup
    config_path = project_root / 'configs' / 'config.yaml'
    
    # Check if config exists
    if not config_path.exists():
        print(f"Configuration file not found: {config_path}")
        print("Using default configuration...")
        config = {
            'model': {
                'input_size': 784,
                'hidden_sizes': [128, 64],
                'output_size': 10,
                'dropout_rate': 0.5
            },
            'training': {
                'batch_size': 64,
                'epochs': 10,
                'learning_rate': 0.001,
                'optimizer': 'adam'
            },
            'seed': 42
        }
    else:
        # Load configuration
        config = load_config(str(config_path))
        print("Configuration loaded")
    
    # Setup logging
    log_dir = project_root / 'logs'
    log_dir.mkdir(exist_ok=True)
    
    # Setup reproducibility
    seed = config.get('seed', 42)
    set_random_seeds(seed)
    print(f"Random seed set to: {seed}")
    
    # Load and prepare data
    batch_size = config['training'].get('batch_size', 64)
    train_loader, val_loader, test_loader = load_sample_data(batch_size)
    
    # Create model
    model_config = config['model']
    model_type = 'simple'
    
    print(f"Creating {model_type} model...")
    model = create_model(model_type, model_config)
    model = model.to(device)
    model.summary()
    
    # Create trainer
    trainer = Trainer(model, config, device)
    
    # Create data loaders
    train_loader, val_loader = prepare_data_loaders(
        # We'll use dummy data for now since MNIST loading is in the data loaders function
        x_train=None, y_train=None, x_val=None, y_val=None,
        batch_size=batch_size
    )
    
    print(f"\n Training configuration:")
    print(f"  Optimizer: {trainer.optimizer}")
    print(f"  Criterion: {trainer.criterion}")
    print(f"  Epochs: {config['training'].get('epochs', 10)}")
    
    # Training
    history = trainer.train(train_loader, val_loader, epochs)
    
    print("\n Training completed successfully!")


if __name__ == "__main__":
    main()
    model = model_wrapper.build_model()
    
    # Compile model
    training_config = config['training']
    model_wrapper.compile_model(
        optimizer=training_config['optimizer'],
        loss=training_config['loss'],
        metrics=training_config['metrics']
    )
    
    print("Model compiled")
    print(f"Model summary:")
    model.summary()
    
    # Setup callbacks
    callbacks = []
    
    # TensorBoard
    if config.get('tensorboard', {}).get('enabled', True):
        tb_callback = create_tensorboard_callback(
            str(project_root / 'logs' / 'tensorboard')
        )
        callbacks.append(tb_callback)
        print("TensorBoard callback added")
    
    # Model checkpoints
    checkpoint_callback = create_checkpoint_callback(
        str(project_root / 'models' / 'checkpoints')
    )
    callbacks.append(checkpoint_callback)
    print("Checkpoint callback added")
    
    # Early stopping
    early_stopping_config = training_config.get('early_stopping', {})
    if early_stopping_config.get('enabled', True):
        early_stopping = create_early_stopping_callback(
            patience=early_stopping_config.get('patience', 10),
            monitor=early_stopping_config.get('monitor', 'val_loss')
        )
        callbacks.append(early_stopping)
        print("Early stopping callback added")
    
    # Create trainer and start training
    trainer = Trainer(model, config)
    
    print("Starting training...")
    history = trainer.train(
        x_train, y_train,
        x_val, y_val,
        callbacks=callbacks
    )
    
    # Evaluate on test set
    print("Evaluating on test set...")
    test_results = trainer.evaluate(x_test, y_test)
    
    # Save the final model
    model_save_path = project_root / 'models' / 'saved_models' / 'final_model'
    trainer.save_model(str(model_save_path))
    
    print("Training completed successfully!")
    print(f"Final test results: {test_results}")
    print(f"Model saved to: {model_save_path}")
    
    # Plot training history (if matplotlib is available)
    try:
        trainer.plot_training_history()
    except:
        print("Training history plotting skipped (matplotlib not available)")
    
    print("\nNext steps:")
    print("  1. View training progress: tensorboard --logdir=logs/tensorboard")
    print("  2. Load saved model: tf.keras.models.load_model('models/saved_models/final_model')")
    print("  3. Experiment with different configurations in configs/config.yaml")


if __name__ == "__main__":
    main()
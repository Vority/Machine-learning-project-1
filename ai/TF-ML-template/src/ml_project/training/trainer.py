"""
Training utilities and trainer class for PyTorch models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List, Union
import logging
from tqdm import tqdm


class Trainer:
    """Main training class for PyTorch models."""
    
    def __init__(self, model: nn.Module, config: Dict[str, Any], device: torch.device = None):
        self.model = model
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        self.logger = logging.getLogger(__name__)
        
        # Setup optimizer and criterion
        self._setup_optimizer()
        self._setup_criterion()
        
    def _setup_optimizer(self):
        """Setup optimizer based on config."""
        training_config = self.config.get('training', {})
        optimizer_name = training_config.get('optimizer', 'adam').lower()
        learning_rate = training_config.get('learning_rate', 0.001)
        
        if optimizer_name == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_name == 'sgd':
            momentum = training_config.get('momentum', 0.9)
            self.optimizer = optim.SGD(self.model.parameters(), lr=learning_rate, momentum=momentum)
        elif optimizer_name == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
            
    def _setup_criterion(self):
        """Setup loss function based on config."""
        training_config = self.config.get('training', {})
        loss_name = training_config.get('loss', 'cross_entropy').lower()
        
        if loss_name in ['cross_entropy', 'crossentropy']:
            self.criterion = nn.CrossEntropyLoss()
        elif loss_name == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_name == 'mae':
            self.criterion = nn.L1Loss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_name}")
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train the model for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        for batch_idx, (data, target) in enumerate(progress_bar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(data)
            loss = self.criterion(outputs, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            if len(target.shape) == 1:  # Classification
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
            
            # Update progress bar
            if len(target.shape) == 1:
                accuracy = 100. * correct / total
                progress_bar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{accuracy:.2f}%'
                })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total if total > 0 else 0
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc="Validation")
            for data, target in progress_bar:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                loss = self.criterion(outputs, target)
                
                running_loss += loss.item()
                if len(target.shape) == 1:  # Classification
                    _, predicted = torch.max(outputs.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()
                
                progress_bar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total if total > 0 else 0
        return epoch_loss, epoch_acc
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: Optional[DataLoader] = None,
              epochs: Optional[int] = None) -> Dict[str, List[float]]:
        """Train the model with given data loaders."""
        
        training_config = self.config.get('training', {})
        epochs = epochs or training_config.get('epochs', 10)
        
        self.logger.info(f"Starting training for {epochs} epochs")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            self.logger.info(f"\nEpoch {epoch+1}/{epochs}")
            
            # Training
            train_loss, train_acc = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            
            # Validation
            if val_loader is not None:
                val_loss, val_acc = self.validate_epoch(val_loader)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
                
                print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
                
                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint('best_model.pth')
                    self.logger.info("✅ New best model saved!")
            
            # Save checkpoint every few epochs
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')
        
        self.logger.info("Training completed!")
        return self.history
    
    def save_checkpoint(self, filename: str, save_dir: Optional[str] = None):
        """Save model checkpoint."""
        if save_dir is None:
            save_dir = self.config.get('paths', {}).get('checkpoints_dir', 'models/checkpoints')
        
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_class': self.model.__class__.__name__,
            'history': self.history
        }
        
        torch.save(checkpoint, save_path / filename)
        self.logger.info(f"Checkpoint saved: {save_path / filename}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        self.logger.info(f"Checkpoint loaded: {filepath}")


# Utility functions for data preparation
def prepare_data_loaders(x_train: np.ndarray, 
                        y_train: np.ndarray,
                        x_val: Optional[np.ndarray] = None,
                        y_val: Optional[np.ndarray] = None,
                        batch_size: int = 32,
                        shuffle: bool = True) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Prepare PyTorch data loaders from numpy arrays."""
    
    # Convert to tensors
    x_train_tensor = torch.FloatTensor(x_train)
    y_train_tensor = torch.LongTensor(y_train)
    
    # Create train dataset and loader
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    
    val_loader = None
    if x_val is not None and y_val is not None:
        x_val_tensor = torch.FloatTensor(x_val)
        y_val_tensor = torch.LongTensor(y_val)
        val_dataset = TensorDataset(x_val_tensor, y_val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader


def normalize_data(x_train: np.ndarray, 
                   x_val: Optional[np.ndarray] = None,
                   x_test: Optional[np.ndarray] = None,
                   method: str = 'standard') -> Tuple[np.ndarray, ...]:
    """Normalize data using different methods."""
    
    if method == 'standard':
        # Standardization (mean=0, std=1)
        mean = np.mean(x_train, axis=0)
        std = np.std(x_train, axis=0)
        std = np.where(std == 0, 1, std)  # Avoid division by zero
        
        x_train_norm = (x_train - mean) / std
        
        results = [x_train_norm]
        if x_val is not None:
            results.append((x_val - mean) / std)
        if x_test is not None:
            results.append((x_test - mean) / std)
            
    elif method == 'minmax':
        # Min-max normalization (0 to 1)
        min_val = np.min(x_train, axis=0)
        max_val = np.max(x_train, axis=0)
        range_val = max_val - min_val
        range_val = np.where(range_val == 0, 1, range_val)  # Avoid division by zero
        
        x_train_norm = (x_train - min_val) / range_val
        
        results = [x_train_norm]
        if x_val is not None:
            results.append((x_val - min_val) / range_val)
        if x_test is not None:
            results.append((x_test - min_val) / range_val)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return tuple(results) if len(results) > 1 else results[0]


def split_data(x: np.ndarray, 
               y: np.ndarray,
               validation_split: float = 0.2,
               test_split: Optional[float] = None,
               random_state: int = 42) -> Tuple[np.ndarray, ...]:
    """Split data into train/validation/test sets."""
    
    rng = np.random.default_rng(random_state)  # Use modern random generator
    indices = rng.permutation(len(x))
    
    if test_split is not None:
        # Three-way split
        test_size = int(len(x) * test_split)
        val_size = int(len(x) * validation_split)
        
        test_indices = indices[:test_size]
        val_indices = indices[test_size:test_size + val_size]
        train_indices = indices[test_size + val_size:]
        
        return (x[train_indices], x[val_indices], x[test_indices],
                y[train_indices], y[val_indices], y[test_indices])
    else:
        # Two-way split
        val_size = int(len(x) * validation_split)
        val_indices = indices[:val_size]
        train_indices = indices[val_size:]
        
        return (x[train_indices], x[val_indices], 
                y[train_indices], y[val_indices])
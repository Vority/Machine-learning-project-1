"""
Utility functions for the PyTorch ML project.
"""

import logging
import yaml
import torch
import numpy as np
import random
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


def get_device(force_cpu: bool = False) -> torch.device:
    """Get the best available device for PyTorch."""
    if force_cpu:
        return torch.device('cpu')
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ CUDA GPU found: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("✓ Apple Silicon GPU (MPS) found")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def setup_device_config(config: Dict[str, Any]) -> torch.device:
    """Configure device settings based on config."""
    device_config = config.get('device', {})
    force_cpu = device_config.get('force_cpu', False)
    cuda_benchmark = device_config.get('cuda_benchmark', True)
    
    device = get_device(force_cpu)
    
    if torch.cuda.is_available() and not force_cpu:
        torch.backends.cudnn.benchmark = cuda_benchmark
        print(f"✓ CUDNN benchmark: {'enabled' if cuda_benchmark else 'disabled'}")
    
    return device


def set_random_seeds(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # Make CUDNN deterministic (at the cost of performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✓ Random seeds set to {seed}")


def save_model(model: torch.nn.Module, filepath: str, 
               optimizer: torch.optim.Optimizer = None, 
               epoch: int = None, loss: float = None):
    """Save PyTorch model and optionally optimizer state."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if loss is not None:
        checkpoint['loss'] = loss
    
    torch.save(checkpoint, filepath)
    print(f"✓ Model saved to {filepath}")


def load_model(model: torch.nn.Module, filepath: str, 
               optimizer: torch.optim.Optimizer = None, device: torch.device = None):
    """Load PyTorch model and optionally optimizer state."""
    if device is None:
        device = get_device()
    
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', None)
    loss = checkpoint.get('loss', None)
    
    print(f"✓ Model loaded from {filepath}")
    return model, optimizer, epoch, loss


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Count total and trainable parameters in a PyTorch model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def get_model_size(model: torch.nn.Module) -> float:
    """Get model size in MB."""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb


def setup_tensorboard_writer(log_dir: str):
    """Setup TensorBoard writer for PyTorch."""
    try:
        from torch.utils.tensorboard import SummaryWriter
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(str(log_path))
    except ImportError:
        print("Warning: TensorBoard not available. Install with: pip install tensorboard")
        return None


def log_metrics_to_tensorboard(writer, metrics: Dict[str, float], step: int):
    """Log metrics to TensorBoard."""
    if writer is not None:
        for metric_name, metric_value in metrics.items():
            writer.add_scalar(metric_name, metric_value, step)


def create_learning_rate_scheduler(optimizer: torch.optim.Optimizer, 
                                 scheduler_type: str = 'step',
                                 **kwargs):
    """Create learning rate scheduler for PyTorch optimizer."""
    if scheduler_type == 'step':
        step_size = kwargs.get('step_size', 10)
        gamma = kwargs.get('gamma', 0.1)
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    
    elif scheduler_type == 'exponential':
        gamma = kwargs.get('gamma', 0.95)
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    
    elif scheduler_type == 'cosine':
        T_max = kwargs.get('T_max', 50)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
    
    elif scheduler_type == 'reduce_on_plateau':
        patience = kwargs.get('patience', 5)
        factor = kwargs.get('factor', 0.5)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience, factor=factor)
    
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")


def format_time(seconds: float) -> str:
    """Format time in seconds to readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def print_model_summary(model: torch.nn.Module, input_size: tuple):
    """Print a detailed summary of the PyTorch model."""
    total_params, trainable_params = count_parameters(model)
    model_size = get_model_size(model)
    
    print("=" * 70)
    print(f"Model: {model.__class__.__name__}")
    print("=" * 70)
    print(f"Input size: {input_size}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {model_size:.2f} MB")
    print("=" * 70)
    print(model)
    print("=" * 70)
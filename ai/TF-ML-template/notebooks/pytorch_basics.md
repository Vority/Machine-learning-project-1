# PyTorch Learning Guide

## Getting Started with PyTorch

This guide will help you learn PyTorch basics within a well-structured ML project. PyTorch is designed to be intuitive and Pythonic, making it perfect for beginners!

### 🎯 Why PyTorch for Beginners?

- **Pythonic**: Feels like native Python code
- **Dynamic**: Build and modify graphs on-the-fly
- **Debugging**: Easy to debug with standard Python tools
- **Community**: Excellent tutorials and documentation
- **Flexibility**: Great for research and experimentation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or install PyTorch directly:
```bash
# CPU only
pip install torch torchvision torchaudio

# CUDA support (GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. Basic PyTorch Operations

#### Creating Tensors

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Create tensors
x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
y = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)

# Different ways to create tensors
zeros = torch.zeros(2, 3)
ones = torch.ones(2, 3)
random = torch.randn(2, 3)  # Normal distribution
uniform = torch.rand(2, 3)  # Uniform [0, 1)

print(f"x shape: {x.shape}")
print(f"x dtype: {x.dtype}")
```

#### Basic Operations

```python
# Element-wise operations
addition = torch.add(x, y)  # or x + y
multiplication = torch.mul(x, y)  # or x * y

# Matrix operations
matmul = torch.matmul(x, y)  # or x @ y

# Reduction operations
sum_all = torch.sum(x)
mean_val = torch.mean(x)
max_val = torch.max(x)

print(f"Addition:\n{addition}")
print(f"Matrix multiplication:\n{matmul}")
```

#### GPU Support

```python
# Check CUDA availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Move tensors to GPU
if torch.cuda.is_available():
    x_gpu = x.to(device)
    print(f"Tensor on GPU: {x_gpu.device}")
```

### 3. Autograd - Automatic Differentiation

PyTorch's autograd system automatically computes gradients:

```python
# Create tensor with gradient tracking
x = torch.tensor([2.0], requires_grad=True)

# Define function
y = x ** 2 + 3 * x + 1

# Compute gradients
y.backward()

print(f"x = {x}")
print(f"y = x² + 3x + 1 = {y}")
print(f"dy/dx = 2x + 3 = {x.grad}")  # Should be 2*2 + 3 = 7
```

### 4. Building Neural Networks

#### Simple Neural Network

```python
class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Create model
model = SimpleNet(784, 128, 10)  # MNIST: 784 -> 128 -> 10
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")
```

#### Convolutional Neural Network

```python
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),  # For 28x28 input
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

cnn_model = SimpleCNN()
```

### 5. Training Workflow

#### Data Loading

```python
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms

# Define transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST stats
])

# Load MNIST dataset
train_dataset = torchvision.datasets.MNIST(
    root='../data/raw', 
    train=True, 
    download=True, 
    transform=transform
)

# Create data loader
train_loader = DataLoader(
    train_dataset, 
    batch_size=64, 
    shuffle=True
)
```

#### Training Loop

```python
# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training function
def train_epoch(model, train_loader, criterion, optimizer, device):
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
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

# Train for one epoch
loss, accuracy = train_epoch(model, train_loader, criterion, optimizer, device)
print(f"Loss: {loss:.4f}, Accuracy: {accuracy:.2f}%")
```

#### Model Saving and Loading

```python
# Save model
torch.save(model.state_dict(), '../models/saved_models/pytorch_model.pth')

# Load model
model = SimpleNet(784, 128, 10)
model.load_state_dict(torch.load('../models/saved_models/pytorch_model.pth'))
model.eval()

# Save entire model (alternative)
torch.save(model, '../models/saved_models/complete_model.pth')
loaded_model = torch.load('../models/saved_models/complete_model.pth')
```

### 6. Key PyTorch Concepts

#### Tensor Operations

```python
# Reshaping
x = torch.randn(2, 3, 4)
x_reshaped = x.view(-1, 12)  # Flatten to (batch_size, features)
x_reshaped2 = x.reshape(6, 4)  # Alternative reshaping

# Indexing and slicing
x = torch.randn(3, 4)
first_row = x[0, :]
first_col = x[:, 0]
subset = x[1:3, 1:3]
```

#### Gradient Control

```python
# Disable gradients for inference
with torch.no_grad():
    outputs = model(test_data)

# Context manager for evaluation
model.eval()  # Set to evaluation mode
with torch.no_grad():
    predictions = model(test_data)

model.train()  # Set back to training mode
```

### 7. Common Patterns

#### Learning Rate Scheduling

```python
from torch.optim.lr_scheduler import StepLR

scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

# In training loop
for epoch in range(epochs):
    train_epoch(model, train_loader, criterion, optimizer, device)
    scheduler.step()  # Update learning rate
```

#### Custom Datasets

```python
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        target = self.targets[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample, target
```

### 🎯 Next Steps

1. **Explore the Project Structure**: Check out `src/ml_project/models/`
2. **Modify Configurations**: Edit files in `configs/`
3. **Run Training**: Execute `python scripts/train_example.py`
4. **Experiment**: Try different architectures and hyperparameters
5. **Learn More**: 
   - [PyTorch Tutorials](https://pytorch.org/tutorials/)
   - [Deep Learning with PyTorch](https://pytorch.org/deep-learning-with-pytorch)
   - [Fast.ai Course](https://www.fast.ai/)

### 🔧 Useful Resources

- **Documentation**: https://pytorch.org/docs/stable/index.html
- **Examples**: https://github.com/pytorch/examples
- **Community**: https://discuss.pytorch.org/
- **Papers with Code**: https://paperswithcode.com/

Happy learning with PyTorch! 🔥
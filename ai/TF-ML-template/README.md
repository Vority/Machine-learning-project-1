# PyTorch ML Project

A well-structured machine learning project template using PyTorch and Python. This project is designed to be modular, scalable, and perfect for learning PyTorch while following best practices.

## 🏗️ Project Structure

```
pytorch-ml-project/
├── data/                    # Data storage
│   ├── raw/                # Original data
│   ├── processed/          # Processed data
│   └── external/           # External data sources
├── models/                 # Trained models
│   ├── saved_models/       # PyTorch model files (.pth)
│   └── checkpoints/        # Training checkpoints
├── notebooks/              # Jupyter notebooks
├── src/ml_project/         # Source code
│   ├── data/              # Data processing
│   ├── models/            # Model architectures
│   ├── training/          # Training utilities
│   └── utils/             # Helper functions
├── tests/                  # Unit tests
├── configs/                # Configuration files
├── scripts/                # Utility scripts
├── logs/                   # Training logs
└── requirements.txt        # Dependencies
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd pytorch-ml-project

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Basic Usage

```python
import torch
import torch.nn as nn
from src.ml_project.models.base_models import create_model
from src.ml_project.training.trainer import Trainer
from src.ml_project.utils.helpers import load_config

# Load configuration
config = load_config('configs/config.yaml')

# Create and build model
model = create_model('simple', config['model'])
model_instance = model.build_model()

# Compile model
model.compile_model(
    optimizer=config['training']['optimizer'],
    loss=config['training']['loss'],
    metrics=config['training']['metrics']
)

# Train model (with your data)
trainer = Trainer(model_instance, config)
# trainer.train(x_train, y_train, x_val, y_val)
```

## 🧠 TensorFlow Learning Path

### 1. **Start with Basics**
- Open `notebooks/tensorflow_basics.md` for fundamental concepts
- Learn about tensors, operations, and basic workflows

### 2. **Understand Project Structure**
- Explore the modular code organization
- Study configuration management in `configs/config.yaml`

### 3. **Build Your First Model**
- Use `src/ml_project/models/base_models.py` as a starting point
- Experiment with different architectures

### 4. **Training Workflow**
- Learn the training pipeline in `src/ml_project/training/trainer.py`
- Understand callbacks, metrics, and model saving

## 📚 Key Features

### ✅ **Modular Architecture**
- Separate modules for data, models, training, and utilities
- Easy to extend and maintain

### ✅ **Configuration Management**
- YAML-based configuration for hyperparameters
- Environment variable support

### ✅ **TensorFlow Best Practices**
- Proper model compilation and training loops
- Built-in callbacks for TensorBoard, checkpoints, and early stopping
- GPU configuration and memory management

### ✅ **Development Tools**
- Pre-configured project structure
- Testing framework setup
- Logging and monitoring utilities

## 🔧 Configuration

Edit `configs/config.yaml` to customize:

```yaml
model:
  name: "your_model"
  architecture: "dense"  # dense, cnn
  input_shape: [784]
  num_classes: 10

training:
  batch_size: 32
  epochs: 50
  learning_rate: 0.001
  optimizer: "adam"
```

## 📊 Model Architectures

### Simple Neural Network
```python
from src.ml_project.models.base_models import SimpleNeuralNetwork

config = {'input_shape': [784], 'hidden_layers': [128, 64], 'num_classes': 10}
model = SimpleNeuralNetwork(config)
```

### Convolutional Neural Network
```python
from src.ml_project.models.base_models import ConvolutionalNN

config = {'input_shape': [28, 28, 1], 'num_classes': 10}
model = ConvolutionalNN(config)
```

## 📈 Monitoring and Visualization

### TensorBoard
```bash
tensorboard --logdir=logs/tensorboard
```

### Training History
The `Trainer` class automatically plots training metrics:
```python
trainer.plot_training_history()
```

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test
python -m pytest tests/test_models.py
```

## 📝 Development Workflow

1. **Data Preparation**: Place raw data in `data/raw/`
2. **Preprocessing**: Create data processing scripts in `src/ml_project/data/`
3. **Model Development**: Define new models in `src/ml_project/models/`
4. **Training**: Use the `Trainer` class for consistent training workflows
5. **Evaluation**: Implement evaluation scripts and metrics
6. **Deployment**: Save models in `models/saved_models/`

## 🎯 Next Steps

- [ ] Add your dataset to `data/raw/`
- [ ] Customize model architecture in `src/ml_project/models/`
- [ ] Modify training configuration in `configs/config.yaml`
- [ ] Run your first training experiment
- [ ] Monitor results with TensorBoard
- [ ] Experiment with different architectures and hyperparameters

## 📖 Learning Resources

- [TensorFlow Official Tutorials](https://www.tensorflow.org/tutorials)
- [Keras Documentation](https://keras.io/)
- [Deep Learning with Python](https://www.manning.com/books/deep-learning-with-python)
- [ML Engineering Best Practices](https://developers.google.com/machine-learning/guides)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Happy Learning with TensorFlow!** 🎉

This project structure will grow with you as you learn more about machine learning and TensorFlow. Start simple, experiment often, and build amazing things!
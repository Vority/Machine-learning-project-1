# TensorFlow Learning Notebook

## Getting Started with TensorFlow

This notebook will help you learn TensorFlow basics within a well-structured ML project.

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Basic TensorFlow Operations

```python
import tensorflow as tf
import numpy as np

# Create tensors
x = tf.constant([[1, 2], [3, 4]])
y = tf.constant([[5, 6], [7, 8]])

# Basic operations
addition = tf.add(x, y)
multiplication = tf.matmul(x, y)
```

### 3. Simple Model Example

```python
# Create a simple sequential model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

### 4. Training Workflow

```python
# Load data (example with MNIST)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocess data
x_train = x_train.reshape(-1, 784).astype('float32') / 255.0
x_test = x_test.reshape(-1, 784).astype('float32') / 255.0

# Train the model
history = model.fit(
    x_train, y_train,
    batch_size=32,
    epochs=5,
    validation_data=(x_test, y_test)
)

# Save the model
model.save('../models/saved_models/simple_model')
```

### Next Steps

1. Explore the project structure
2. Modify configuration files in `configs/`
3. Create custom models in `src/ml_project/models/`
4. Implement training scripts in `src/ml_project/training/`
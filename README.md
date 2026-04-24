# MNIST Neural Network from Scratch

A complete but simple implementation of a Multilayer Perceptron (MLP) for digit classification, built entirely with **NumPy** (no PyTorch/TensorFlow).

## Features
- **Manual Backpropagation**: Implemented using the chain rule.
- **Optimizers**: Includes both standard **Gradient Descent** and the **Adam Optimizer**.
- **Activation Functions**: ReLU for hidden layers and Softmax for the output.
- **Comparison**: Automatically compares GD vs Adam performance during training.
- **Interactive UI**: Draw your own digits and see the model predict them in real-time.

## Project Structure
- `model.py`: Core neural network logic, weight initialization, forward/backward passes, and optimizers.
- `train.py`: Data loading, mini-batch training loop, and optimizer comparison.
- `app.py`: Streamlit-based user interface for real-time predictions.

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
This will download the MNIST dataset, train two models (one with GD, one with Adam), compare their performance, and save the best model weights.
```bash
python train.py
```

### 3. Launch the Web App
Once training is complete and `mnist_weights.pkl` is generated, run the Streamlit app:
```bash
streamlit run app.py
```

## Architecture
- **Input Layer**: 784 neurons (28x28 pixels)
- **Hidden Layer 1**: 128 neurons (ReLU)
- **Hidden Layer 2**: 128 neurons (ReLU)
- **Output Layer**: 10 neurons (Softmax)
- **Loss Function**: Cross-Entropy

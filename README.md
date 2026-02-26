# Fashion MNIST Classifier

A deep learning project implementing a Convolutional Neural Network (CNN) to classify fashion items from the Fashion MNIST dataset.

## Features

- 🧠 Custom CNN with batch normalization and dropout
- 🚀 GPU acceleration (RTX 3050 optimized)
- 📊 Training visualizations and confusion matrices
- 💾 Model save/load functionality
- 🔧 Modular and clean code structure

## Requirements

- Python 3.8+
- PyTorch 2.0+
- 4GB+ RAM
- CUDA-capable GPU (optional)

## Installation

```bash
# Clone repository
git clone https://github.com/andreasliakos/fashion-mnist-classifier.git
cd fashion-mnist-classifier

# Install dependencies
pip install torch torchvision torchaudio matplotlib numpy seaborn scikit-learn tqdm

Usage

# Train model
python main.py --mode train --epochs 10

# Evaluate model
python main.py --mode evaluate --model_path ./models/fashion_mnist_model.pth
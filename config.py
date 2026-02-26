import torch

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset configuration
CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
NUM_CLASSES = 10
IMG_SIZE = 28
IMG_CHANNELS = 1

# Training hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 10

# Model architecture
CONV_LAYERS = [32, 64, 128]  # Number of filters in each conv layer
FC_LAYERS = [256, 128]  # Size of fully connected layers
DROPOUT_RATES = [0.5, 0.3]  # Dropout rates for FC layers

# Paths
DATA_DIR = "./data"
MODEL_SAVE_PATH = "./models/fashion_mnist_model.pth"
PLOTS_DIR = "./plots"

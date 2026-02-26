import torch.nn as nn
import torch.nn.functional as F
from config import CONV_LAYERS, FC_LAYERS, DROPOUT_RATES, NUM_CLASSES


class ConvBlock(nn.Module):
    """Single convolutional block: Conv2d -> ReLU -> BatchNorm -> MaxPool"""

    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = self.bn(x)
        x = self.pool(x)
        return x


class FCLayer(nn.Module):
    """Fully connected block: Linear -> ReLU -> Dropout"""

    def __init__(self, in_features, out_features, dropout_rate):
        super(FCLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = F.relu(self.linear(x))
        x = self.dropout(x)
        return x


class FashionCNN(nn.Module):
    """Complete CNN model for Fashion MNIST"""

    def __init__(self):
        super(FashionCNN, self).__init__()

        # Build convolutional layers dynamically
        self.conv_blocks = nn.ModuleList()
        in_channels = 1  # Grayscale images

        for out_channels in CONV_LAYERS:
            self.conv_blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels

        # Calculate the size after convolutions
        # After 3 conv layers with 2x2 pooling, 28x28 -> 14x14 -> 7x7 -> 3x3
        self.conv_output_size = CONV_LAYERS[-1] * 3 * 3

        # Build fully connected layers
        self.fc_blocks = nn.ModuleList()
        in_features = self.conv_output_size

        for i, out_features in enumerate(FC_LAYERS):
            self.fc_blocks.append(FCLayer(in_features, out_features, DROPOUT_RATES[i]))
            in_features = out_features

        # Output layer
        self.output_layer = nn.Linear(in_features, NUM_CLASSES)
        self.flatten = nn.Flatten()

    def forward(self, x):
        # Pass through convolutional blocks
        for conv_block in self.conv_blocks:
            x = conv_block(x)

        # Flatten and pass through FC blocks
        x = self.flatten(x)
        for fc_block in self.fc_blocks:
            x = fc_block(x)

        # Output layer
        x = self.output_layer(x)
        return x

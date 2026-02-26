import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
from config import BATCH_SIZE, DATA_DIR


class DataLoaderFactory:
    """Factory class for creating data loaders"""

    def __init__(self):
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),  # Normalize to [-1, 1]
            ]
        )

    def get_transform(self, augment=False):
        """Get data transformations"""
        if not augment:
            return self.transform

        # Add data augmentation for training
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

    def create_loaders(self, val_split=0.1):
        """
        Create train, validation, and test loaders

        Args:
            val_split: Fraction of training data to use for validation
        """
        # Load full datasets
        train_dataset = torchvision.datasets.FashionMNIST(
            root=DATA_DIR,
            train=True,
            download=True,
            transform=self.get_transform(augment=True),
        )

        test_dataset = torchvision.datasets.FashionMNIST(
            root=DATA_DIR,
            train=False,
            download=True,
            transform=self.get_transform(augment=False),
        )

        # Split training into train and validation
        dataset_size = len(train_dataset)
        indices = list(range(dataset_size))
        split = int(np.floor(val_split * dataset_size))

        np.random.shuffle(indices)
        train_indices, val_indices = indices[split:], indices[:split]

        train_subset = Subset(train_dataset, train_indices)
        val_subset = Subset(train_dataset, val_indices)

        # Create data loaders
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

        return {"train": train_loader, "val": val_loader, "test": test_loader}

    def get_class_distribution(self, loader):
        """Get class distribution in a dataset"""
        labels = []
        for _, batch_labels in loader:
            labels.extend(batch_labels.numpy())

        unique, counts = np.unique(labels, return_counts=True)
        return dict(zip(unique, counts))

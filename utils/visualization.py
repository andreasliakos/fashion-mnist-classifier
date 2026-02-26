import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import os
from config import CLASSES, PLOTS_DIR


class Visualizer:
    """Handles all visualization tasks"""

    def __init__(self):
        os.makedirs(PLOTS_DIR, exist_ok=True)

    def plot_training_history(self, history):
        """Plot training and validation curves"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss plot
        axes[0].plot(history["train_loss"], label="Train Loss", marker="o")
        axes[0].plot(history["val_loss"], label="Validation Loss", marker="s")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training and Validation Loss")
        axes[0].legend()
        axes[0].grid(True)

        # Accuracy plot
        axes[1].plot(history["train_acc"], label="Train Accuracy", marker="o")
        axes[1].plot(history["val_acc"], label="Validation Accuracy", marker="s")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)")
        axes[1].set_title("Training and Validation Accuracy")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "training_history.png"), dpi=150)
        plt.show()

    def plot_confusion_matrix(self, labels, predictions):
        """Plot confusion matrix"""
        cm = confusion_matrix(labels, predictions)

        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            square=True,
            cbar_kws={"shrink": 0.8},
        )
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
        plt.show()

    def plot_sample_predictions(self, images, true_labels, pred_labels, num_samples=10):
        """Plot sample predictions with true and predicted labels"""
        num_samples = min(num_samples, len(images))
        cols = 5
        rows = (num_samples + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        axes = axes.flatten() if rows > 1 else [axes]

        for i in range(num_samples):
            ax = axes[i]
            img = images[i].squeeze()

            ax.imshow(img, cmap="gray")
            color = "green" if pred_labels[i] == true_labels[i] else "red"

            title = f"True: {CLASSES[true_labels[i]]}\nPred: {CLASSES[pred_labels[i]]}"
            ax.set_title(title, color=color, fontsize=10)
            ax.axis("off")

        # Hide empty subplots
        for i in range(num_samples, len(axes)):
            axes[i].axis("off")

        plt.suptitle(
            "Model Predictions on Sample Images", fontsize=14, fontweight="bold"
        )
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "sample_predictions.png"), dpi=150)
        plt.show()

    def plot_class_distribution(self, class_counts):
        """Plot class distribution in dataset"""
        plt.figure(figsize=(12, 6))

        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        colors = plt.cm.viridis(np.linspace(0, 1, len(classes)))

        bars = plt.bar(classes, counts, color=colors)
        plt.xlabel("Class")
        plt.ylabel("Number of Samples")
        plt.title("Class Distribution in Dataset")
        plt.xticks(classes, CLASSES, rotation=45, ha="right")

        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{count}",
                ha="center",
                va="bottom",
            )

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "class_distribution.png"), dpi=150)
        plt.show()

    def plot_confidence_histogram(self, probabilities, labels, predictions):
        """Plot confidence scores histogram"""
        plt.figure(figsize=(10, 6))

        # Separate correct and incorrect predictions
        correct_mask = predictions == labels
        correct_conf = np.max(probabilities[correct_mask], axis=1)
        incorrect_conf = np.max(probabilities[~correct_mask], axis=1)

        plt.hist(
            correct_conf,
            bins=30,
            alpha=0.7,
            label="Correct Predictions",
            color="green",
            edgecolor="black",
        )
        plt.hist(
            incorrect_conf,
            bins=30,
            alpha=0.7,
            label="Incorrect Predictions",
            color="red",
            edgecolor="black",
        )

        plt.xlabel("Confidence Score")
        plt.ylabel("Frequency")
        plt.title("Prediction Confidence Distribution")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "confidence_distribution.png"), dpi=150)
        plt.show()

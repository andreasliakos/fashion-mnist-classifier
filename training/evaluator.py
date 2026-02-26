import torch
import numpy as np
from sklearn.metrics import classification_report
from config import device, CLASSES


class ModelEvaluator:
    """Handles model evaluation"""

    def __init__(self, model, test_loader):
        self.model = model
        self.test_loader = test_loader
        self.device = device

    def evaluate(self):
        """Evaluate model on test set"""
        self.model.eval()
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []
        all_probabilities = []

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        accuracy = 100.0 * correct / total

        return {
            "accuracy": accuracy,
            "predictions": np.array(all_predictions),
            "labels": np.array(all_labels),
            "probabilities": np.array(all_probabilities),
        }

    def get_classification_report(self, results):
        """Generate detailed classification report"""
        return classification_report(
            results["labels"], results["predictions"], target_names=CLASSES, digits=4
        )

    def get_misclassified_samples(self, results, num_samples=10):
        """Get misclassified samples for analysis"""
        mask = results["predictions"] != results["labels"]
        misclassified_indices = np.where(mask)[0]

        if len(misclassified_indices) > num_samples:
            misclassified_indices = np.random.choice(
                misclassified_indices, num_samples, replace=False
            )

        return {
            "indices": misclassified_indices,
            "true_labels": results["labels"][misclassified_indices],
            "pred_labels": results["predictions"][misclassified_indices],
            "confidences": np.max(
                results["probabilities"][misclassified_indices], axis=1
            ),
        }

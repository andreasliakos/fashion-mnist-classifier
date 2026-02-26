import torch
import os
import json
from datetime import datetime
from config import MODEL_SAVE_PATH, CLASSES


class ModelManager:
    """Handles model persistence and management"""

    @staticmethod
    def save_model(model, optimizer=None, history=None, path=MODEL_SAVE_PATH):
        """Save model with metadata"""
        os.makedirs(os.path.dirname(path), exist_ok=True)

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "timestamp": datetime.now().isoformat(),
        }

        if optimizer:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()

        if history:
            checkpoint["history"] = history

        torch.save(checkpoint, path)
        print(f"✅ Model saved to {path}")

        # Also save metadata as JSON for easy reading
        metadata_path = path.replace(".pth", "_metadata.json")
        metadata = {
            "classes": CLASSES,
            "num_classes": len(CLASSES),
            "timestamp": datetime.now().isoformat(),
            "history_summary": (
                {
                    "final_train_acc": history["train_acc"][-1] if history else None,
                    "final_val_acc": history["val_acc"][-1] if history else None,
                    "best_val_acc": max(history["val_acc"]) if history else None,
                }
                if history
                else {}
            ),
        }

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    @staticmethod
    def load_model(model_class, path=MODEL_SAVE_PATH, device="cpu"):
        """Load model from checkpoint"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"No model found at {path}")

        checkpoint = torch.load(path, map_location=device)

        # Initialize model
        model = model_class()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        print(f"✅ Model loaded from {path}")

        return {
            "model": model,
            "classes": checkpoint.get("classes", CLASSES),
            "history": checkpoint.get("history", None),
            "timestamp": checkpoint.get("timestamp", "unknown"),
        }

    @staticmethod
    def get_model_size(path=MODEL_SAVE_PATH):
        """Get model file size"""
        if os.path.exists(path):
            size_bytes = os.path.getsize(path)
            size_mb = size_bytes / (1024 * 1024)
            return size_mb
        return None

    @staticmethod
    def list_saved_models(directory="./models"):
        """List all saved models in directory"""
        if not os.path.exists(directory):
            return []

        models = []
        for file in os.listdir(directory):
            if file.endswith(".pth"):
                model_path = os.path.join(directory, file)
                size_mb = ModelManager.get_model_size(model_path)
                modified_time = os.path.getmtime(model_path)

                models.append(
                    {
                        "name": file,
                        "path": model_path,
                        "size_mb": size_mb,
                        "modified": datetime.fromtimestamp(modified_time).isoformat(),
                    }
                )

        return models

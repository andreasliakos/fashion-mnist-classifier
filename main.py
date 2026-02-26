import argparse
from config import device, EPOCHS
from models.cnn_model import FashionCNN
from data.dataset import DataLoaderFactory
from training.trainer import ModelTrainer
from training.evaluator import ModelEvaluator
from utils.visualization import Visualizer
from utils.model_utils import ModelManager


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Fashion MNIST Classifier")
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "predict"],
        help="Mode to run",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Number of epochs to train"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to saved model for evaluation",
    )
    return parser.parse_args()


def train_mode():
    """Run training mode"""
    print("🚀 Starting training mode...")

    # Load data
    print("📊 Loading data...")
    data_factory = DataLoaderFactory()
    loaders = data_factory.create_loaders()

    # Initialize model
    print("🧠 Initializing model...")
    model = FashionCNN().to(device)

    # Train model
    trainer = ModelTrainer(model, loaders["train"], loaders["val"])
    history = trainer.train(args.epochs)

    # Evaluate on test set
    print("\n📈 Evaluating on test set...")
    evaluator = ModelEvaluator(model, loaders["test"])
    results = evaluator.evaluate()

    print(f"\n🎯 Test Accuracy: {results['accuracy']:.2f}%")
    print("\n" + evaluator.get_classification_report(results))

    # Visualize results
    print("\n🎨 Generating visualizations...")
    viz = Visualizer()
    viz.plot_training_history(history)
    viz.plot_confusion_matrix(results["labels"], results["predictions"])

    # Get sample images for visualization
    sample_images, sample_labels = next(iter(loaders["test"]))
    sample_images = sample_images[:10].cpu().numpy()
    viz.plot_sample_predictions(
        sample_images, results["labels"][:10], results["predictions"][:10]
    )

    # Save model
    print("\n💾 Saving model...")
    ModelManager.save_model(model, history=history)

    print("\n✅ Training complete!")


def evaluate_mode():
    """Run evaluation mode"""
    print("📊 Starting evaluation mode...")

    # Load model
    model_path = args.model_path or "./models/fashion_mnist_model.pth"
    print(f"📂 Loading model from {model_path}...")

    loaded = ModelManager.load_model(FashionCNN, model_path, device)
    model = loaded["model"]

    # Load test data
    data_factory = DataLoaderFactory()
    loaders = data_factory.create_loaders()

    # Evaluate
    evaluator = ModelEvaluator(model, loaders["test"])
    results = evaluator.evaluate()

    print(f"\n🎯 Test Accuracy: {results['accuracy']:.2f}%")
    print("\n" + evaluator.get_classification_report(results))

    # Get misclassified samples
    misclassified = evaluator.get_misclassified_samples(results)
    print(f"\n🔍 Found {len(misclassified['indices'])} misclassified samples")

    # Visualize
    viz = Visualizer()
    viz.plot_confusion_matrix(results["labels"], results["predictions"])
    viz.plot_confidence_histogram(
        results["probabilities"], results["labels"], results["predictions"]
    )


def main():
    """Main function"""
    global args
    args = parse_args()

    print("=" * 60)
    print("Fashion MNIST Classifier")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Mode: {args.mode}")
    print("=" * 60)

    if args.mode == "train":
        train_mode()
    elif args.mode == "evaluate":
        evaluate_mode()
    elif args.mode == "predict":
        print("Predict mode coming soon!")

    print("\n✨ Done!")


if __name__ == "__main__":
    main()

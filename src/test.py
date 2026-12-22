
import logging
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from model import PlantCNN
from dataset import main as load_data


logger = logging.getLogger(__name__)


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/plant_cnn.pth")
NUM_CLASSES = 38


def evaluate():

    logger.info("Starting model evaluation on %s.", DEVICE)

    try:

        # Load Dataset
        _, _, test_loader = load_data()

        logger.info(
            "Test dataset loaded successfully. Total batches: %d",
            len(test_loader)
        )

        # Load Model
        model = PlantCNN(num_classes=NUM_CLASSES).to(DEVICE)

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location=DEVICE,
                weights_only=True
            )
        )

        model.eval()

        logger.info("Trained model loaded successfully.")

        criterion = nn.CrossEntropyLoss()

        running_loss = 0.0

        all_labels = []
        all_predictions = []

        # Testing
        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)

                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())

        # Calculate Metrics
        test_loss = running_loss / len(test_loader.dataset)

        accuracy = accuracy_score(
            all_labels,
            all_predictions
        )

        logger.info("Model evaluation completed successfully.")

        logger.info("Test Loss: %.4f", test_loss)

        logger.info(
            "Test Accuracy: %.2f%%",
            accuracy * 100
        )

        # Classification Report
        report = classification_report(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            zero_division=0
        )

        logger.info("Classification Report:\n%s", report)

        return test_loss, accuracy, report

    except Exception:

        logger.exception("Model evaluation failed.")
        raise


if __name__ == "__main__":

    evaluate()

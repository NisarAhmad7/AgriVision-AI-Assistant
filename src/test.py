
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from model import PlantCNN
from dataset import main as load_data


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/plant_cnn.pth")
NUM_CLASSES = 38


def evaluate():

    print("Device:", DEVICE)

    # Load Dataset
    _, _, test_loader = load_data()

    # Load Model
    model = PlantCNN(num_classes=NUM_CLASSES).to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    )

    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    # Testing
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Forward Pass
            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            # Predictions
            _, predicted = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    # Calculate Metrics
    test_loss = running_loss / len(test_loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    print("\n========== TEST RESULTS ==========")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Classification Report
    print("\nClassification Report:")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
    )



if __name__ == "__main__":
    evaluate()

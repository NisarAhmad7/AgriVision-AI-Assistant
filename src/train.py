
import logging
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from model import PlantCNN
from dataset import main as load_data


logger = logging.getLogger(__name__)


# Configuration
EPOCHS = 25
LEARNING_RATE = 0.001
NUM_CLASSES = 38

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/plant_cnn.pth")


def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


def main():

    logger.info("Starting model training on %s.", DEVICE)

    try:

        # Load Data
        train_loader, val_loader, test_loader = load_data()

        logger.info(
            "Data loaded successfully | Train batches: %d | Validation batches: %d",
            len(train_loader),
            len(val_loader)
        )

        # Initialize Model
        model = PlantCNN(num_classes=NUM_CLASSES).to(DEVICE)

        # Loss Function
        criterion = nn.CrossEntropyLoss()

        # Optimizer
        optimizer = optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        # Create model directory
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

        best_val_accuracy = 0.0

        logger.info(
            "Training configuration | Epochs: %d | Learning rate: %f",
            EPOCHS,
            LEARNING_RATE
        )

        # Training Loop
        for epoch in range(EPOCHS):

            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )

            val_loss, val_acc = validate(
                model,
                val_loader,
                criterion
            )

            logger.info(
                "Epoch [%d/%d] | Train Loss: %.4f | Train Accuracy: %.2f%% | Validation Loss: %.4f | Validation Accuracy: %.2f%%",
                epoch + 1,
                EPOCHS,
                train_loss,
                train_acc,
                val_loss,
                val_acc
            )

            # Save best model
            if val_acc > best_val_accuracy:

                best_val_accuracy = val_acc

                torch.save(
                    model.state_dict(),
                    MODEL_PATH
                )

                logger.info(
                    "Best model saved. Validation accuracy: %.2f%% | Path: %s",
                    best_val_accuracy,
                    MODEL_PATH
                )

        logger.info("Training completed successfully.")

        logger.info(
            "Best validation accuracy: %.2f%%",
            best_val_accuracy
        )

        logger.info("Model saved at: %s", MODEL_PATH)

    except Exception:

        logger.exception("Model training failed.")
        raise


if __name__ == "__main__":

    main()

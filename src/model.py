
import logging
import torch
import torch.nn as nn


logger = logging.getLogger(__name__)


class PlantCNN(nn.Module):

    def __init__(self, num_classes=38):

        super(PlantCNN, self).__init__()

        logger.info(
            "Initializing PlantCNN with %d output classes.",
            num_classes
        )

        # Block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Block 4
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Classification
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

        logger.info("PlantCNN initialized successfully.")

    def forward(self, x):

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


if __name__ == "__main__":

    logger.info("Starting PlantCNN model test.")

    try:

        model = PlantCNN(num_classes=38)

        dummy_input = torch.randn(32, 3, 128, 128)

        output = model(dummy_input)

        total_parameters = sum(
            p.numel() for p in model.parameters()
        )

        logger.info("Model test completed successfully.")
        logger.info("Output shape: %s", output.shape)
        logger.info("Total model parameters: %d", total_parameters)

    except Exception:

        logger.exception("PlantCNN model test failed.")
        raise

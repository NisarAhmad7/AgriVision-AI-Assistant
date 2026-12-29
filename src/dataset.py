
import logging
import torch

from pathlib import Path
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from src.data_preprocessing import preproce


logger = logging.getLogger(__name__)


# Configuration
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
NUM_WORKERS = 0


# Image transformations
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])


# Custom PyTorch Dataset
class PlantDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.paths = dataframe["image_path"].tolist()
        self.labels = dataframe["label_encoded"].tolist()

        self.transform = transform

        if len(self.paths) != len(self.labels):
            raise ValueError(
                "Image paths and labels have different lengths."
            )

        logger.info(
            "PlantDataset initialized with %d images.",
            len(self.paths)
        )

    def __len__(self):

        return len(self.paths)

    def __getitem__(self, index):

        image_path = self.paths[index]
        label = self.labels[index]

        try:

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                if self.transform:
                    image = self.transform(image)

            label = torch.tensor(
                label,
                dtype=torch.long
            )

            return image, label

        except Exception:

            logger.exception(
                "Failed to load image: %s",
                image_path
            )

            raise


# DataLoader Initialization
def main():

    logger.info(
        "Starting dataset and DataLoader initialization."
    )

    # Load preprocessed data
    train_df, val_df, test_df = preproce()

    # Create datasets
    train_dataset = PlantDataset(
        train_df,
        transform=transform
    )

    val_dataset = PlantDataset(
        val_df,
        transform=transform
    )

    test_dataset = PlantDataset(
        test_df,
        transform=transform
    )

    logger.info(
        "Train, validation, and test datasets created."
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    logger.info(
        "DataLoaders created | Train: %d | Validation: %d | Test: %d",
        len(train_loader),
        len(val_loader),
        len(test_loader)
    )

    logger.info(
        "DataLoader initialization completed successfully."
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = main()

    images, labels = next(iter(train_loader))

    logger.info(
        "First batch | Images: %s | Labels: %s",
        images.shape,
        labels.shape
    )

    logger.info("Dataset loaded successfully.")

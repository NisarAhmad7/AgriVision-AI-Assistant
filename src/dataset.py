
import logging
import torch

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from data_preprocessing import preproce


logger = logging.getLogger(__name__)


IMG_SIZE = (128, 128)
BATCH_SIZE = 32


class PlantDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.paths = dataframe["image_path"].values
        self.labels = dataframe["label_encoded"].values
        self.transform = transform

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

            image = Image.open(image_path).convert("RGB")

            if self.transform:
                image = self.transform(image)

            label = torch.tensor(label, dtype=torch.long)

            return image, label

        except Exception:

            logger.exception(
                "Failed to load image: %s",
                image_path
            )
            raise


def main():

    logger.info("Starting dataset and DataLoader initialization.")

    train_df, val_df, test_df = preproce()

    # Image transformations
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor()
    ])

    # Create datasets
    train_dataset = PlantDataset(train_df, transform=transform)
    val_dataset = PlantDataset(val_df, transform=transform)
    test_dataset = PlantDataset(test_df, transform=transform)

    logger.info("Train, validation, and test datasets created.")

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    logger.info(
        "DataLoaders created | Train batches: %d | Validation batches: %d | Test batches: %d",
        len(train_loader),
        len(val_loader),
        len(test_loader)
    )

    logger.info("DataLoader initialization completed successfully.")

    return train_loader, val_loader, test_loader


if __name__ == "__main__":

    train_loader, val_loader, test_loader = main()

    logger.info("Dataset loaded successfully.")

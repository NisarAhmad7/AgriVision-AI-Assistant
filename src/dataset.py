import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from data_preprocessing import preproce




IMG_SIZE = (128, 128)
BATCH_SIZE = 32


class PlantDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.paths = dataframe["image_path"].values
        self.labels = dataframe["label_encoded"].values
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):

        image_path = self.paths[index]
        label = self.labels[index]

        # Read image
        image = Image.open(image_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        # Convert label to tensor
        label = torch.tensor(label, dtype=torch.long)

        return image, label


    
def main():

    train_df, val_df, test_df = preproce()

    # Image transformations
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor()  # Converts pixels to [0, 1]
    ])


    # Create datasets
    train_dataset = PlantDataset(train_df, transform=transform)
    val_dataset = PlantDataset(val_df, transform=transform)
    test_dataset = PlantDataset(test_df, transform=transform)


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

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = main()

    print("Dataset loaded successfully!")

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Test batches:", len(test_loader))
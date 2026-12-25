
import logging
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)


def preproce():

    logger.info("Starting dataset preprocessing.")

    # Dataset path
    dataset_path = Path(
    r"I:\Data\plantvillage dataset\dataset\color"
)

    if not dataset_path.exists():
        logger.error("Dataset directory does not exist: %s", dataset_path)
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # Collect image paths and labels
    data = []

    for class_folder in dataset_path.iterdir():

        if class_folder.is_dir():

            label = class_folder.name

            for image_path in class_folder.iterdir():

                if image_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:

                    data.append({
                        "image_path": str(image_path),
                        "label": label
                    })

    # Create DataFrame
    df = pd.DataFrame(data)

    logger.info("Dataset loaded successfully.")
    logger.info("Total images: %d", len(df))

    if df.empty:
        logger.error("No images found in dataset.")
        raise ValueError("Dataset contains no valid images.")

    logger.info("Total classes: %d", df["label"].nunique())

    # Encode labels
    encoder = LabelEncoder()

    df["label_encoded"] = encoder.fit_transform(df["label"])

    label_mapping = dict(
        zip(encoder.classes_, encoder.transform(encoder.classes_))
    )

    logger.info("Label encoding completed.")
    logger.debug("Label mapping: %s", label_mapping)

    # Sample dataset
    df = df.sample(
        n=min(5000, len(df)),
        random_state=42
    ).reset_index(drop=True)

    logger.info("Selected %d images for preprocessing.", len(df))

    # Split training and temporary data
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label_encoded"],
        random_state=42
    )

    # Split temporary data into validation and test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label_encoded"],
        random_state=42
    )

    logger.info(
        "Dataset splitting completed | Train: %d | Validation: %d | Test: %d",
        len(train_df),
        len(val_df),
        len(test_df)
    )

    logger.info("Dataset preprocessing completed successfully.")

    return train_df, val_df, test_df

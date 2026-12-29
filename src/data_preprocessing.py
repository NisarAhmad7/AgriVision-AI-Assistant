
import json
import logging
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "color"
CLASS_NAMES_PATH = BASE_DIR / "src" / "class_names.json"

NUM_CLASSES = 38


def preproce():

    logger.info("Starting dataset preprocessing.")

    # Check dataset directory
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Collect image paths and labels
    data = []

    for class_folder in sorted(DATASET_PATH.iterdir()):

        if not class_folder.is_dir():
            continue

        label = class_folder.name

        for image_path in class_folder.iterdir():

            if image_path.suffix.lower() in [
                ".jpg", ".jpeg", ".png"
            ]:
                data.append({
                    "image_path": str(image_path),
                    "label": label
                })

    # Create DataFrame
    df = pd.DataFrame(data)

    if df.empty:
        raise ValueError("Dataset contains no valid images.")

    logger.info("Total images: %d", len(df))

    # Encode labels
    encoder = LabelEncoder()
    df["label_encoded"] = encoder.fit_transform(df["label"])

    # Get class names in exact encoder order
    class_names = encoder.classes_.tolist()

    # Validate number of classes
    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, "
            f"but found {len(class_names)}."
        )

    # Create src directory if needed
    CLASS_NAMES_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save class names
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=4)

    logger.info(
        "Saved %d class names to %s",
        len(class_names),
        CLASS_NAMES_PATH
    )

    # Sample dataset
    df = df.sample(
        n=min(5000, len(df)),
        random_state=42
    ).reset_index(drop=True)

    logger.info("Selected %d images.", len(df))

    # Split training and temporary data
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label_encoded"],
        random_state=42
    )

    # Split validation and test data
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label_encoded"],
        random_state=42
    )

    logger.info(
        "Dataset splitting completed | "
        "Train: %d | Validation: %d | Test: %d",
        len(train_df),
        len(val_df),
        len(test_df)
    )

    logger.info("Preprocessing completed successfully.")

    return train_df, val_df, test_df


if __name__ == "__main__":
    preproce()

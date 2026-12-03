import os
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split



def preproce():

    # Dataset path
    dataset_path = Path(r"I:\Data\plantvillage dataset\Dataset")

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
    print("======== dataset info ========")
    print(df.head())
    print("Total images:", len(df))
    print("Total classes:", df["label"].nunique())
    print("==================================")

    encoder = LabelEncoder()

    df["label_encoded"] = encoder.fit_transform(df["label"])

    # See label mapping
    label_mapping = dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))

    print(label_mapping)

    df = df.sample(n=5000, random_state=42).reset_index(drop=True)

    # First: separate 80% training and 20% temporary data
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label_encoded"],
        random_state=42
    )

    # Then: split temporary data into validation and test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label_encoded"],
        random_state=42
    )
    print("=======================")
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))
    print("========================")

    return train_df, val_df, test_df

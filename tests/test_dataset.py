import pandas as pd
import pytest
import torch
from PIL import Image

from dataset import PlantDataset


def test_plant_dataset_loads_rgb_image_and_returns_long_label(tmp_path):
    image_path = tmp_path / "leaf.png"
    Image.new("RGB", (40, 30), color=(20, 120, 30)).save(image_path)

    frame = pd.DataFrame({
        "image_path": [str(image_path)],
        "label_encoded": [7],
    })

    dataset = PlantDataset(frame)
    image, label = dataset[0]

    assert image.mode == "RGB"
    assert isinstance(label, torch.Tensor)
    assert label.dtype == torch.long
    assert label.item() == 7


def test_plant_dataset_applies_transform(tmp_path):
    image_path = tmp_path / "leaf.png"
    Image.new("RGB", (40, 30), color=(20, 120, 30)).save(image_path)

    frame = pd.DataFrame({
        "image_path": [str(image_path)],
        "label_encoded": [2],
    })

    transform = lambda image: torch.zeros(3, 128, 128)
    dataset = PlantDataset(frame, transform=transform)
    image, label = dataset[0]

    assert image.shape == (3, 128, 128)
    assert label.item() == 2


def test_plant_dataset_length_matches_dataframe(tmp_path):
    image_path = tmp_path / "leaf.png"
    Image.new("RGB", (8, 8)).save(image_path)

    frame = pd.DataFrame({
        "image_path": [str(image_path), str(image_path)],
        "label_encoded": [0, 1],
    })

    assert len(PlantDataset(frame)) == 2


def test_plant_dataset_raises_for_missing_image(tmp_path):
    frame = pd.DataFrame({
        "image_path": [str(tmp_path / "missing.png")],
        "label_encoded": [0],
    })

    with pytest.raises(FileNotFoundError):
        PlantDataset(frame)[0]

import pandas as pd
import pytest

import data_preprocessing as preprocessing


class FakeImagePath:
    def __init__(self, path):
        self.path = str(path)
        self.name = self.path.rsplit("/", 1)[-1]
        self.suffix = "." + self.name.rsplit(".", 1)[-1] if "." in self.name else ""

    def __str__(self):
        return self.path


class FakeClassFolder:
    def __init__(self, name, images):
        self.name = name
        self._images = images

    def is_dir(self):
        return True

    def iterdir(self):
        return iter(self._images)


class FakeRoot:
    def __init__(self, folders):
        self._folders = folders

    def iterdir(self):
        return iter(self._folders)


def test_preproce_collects_images_encodes_labels_and_splits_data(monkeypatch):
    # 10 classes x 20 images = 200 rows; enough examples for stratified splits.
    folders = []
    for class_index in range(10):
        name = f"class_{class_index}"
        images = [
            FakeImagePath(f"/fake/{name}/image_{image_index}.jpg")
            for image_index in range(20)
        ]
        # A non-image file must be ignored.
        images.append(FakeImagePath(f"/fake/{name}/notes.txt"))
        folders.append(FakeClassFolder(name, images))

    monkeypatch.setattr(
        preprocessing,
        "Path",
        lambda *_args, **_kwargs: FakeRoot(folders),
    )
    monkeypatch.setattr(pd.DataFrame, "sample", lambda self, n, random_state: self.copy())

    train_df, val_df, test_df = preprocessing.preproce()

    assert len(train_df) == 160
    assert len(val_df) == 20
    assert len(test_df) == 20

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    assert len(combined) == 200
    assert set(combined.columns) == {"image_path", "label", "label_encoded"}
    assert combined["label"].nunique() == 10
    assert combined["label_encoded"].nunique() == 10
    assert combined["image_path"].str.endswith(".jpg").all()


def test_preproce_uses_reproducible_split(monkeypatch):
    folders = []
    for class_index in range(10):
        name = f"class_{class_index}"
        images = [
            FakeImagePath(f"/fake/{name}/{i}.png")
            for i in range(20)
        ]
        folders.append(FakeClassFolder(name, images))

    monkeypatch.setattr(
        preprocessing,
        "Path",
        lambda *_args, **_kwargs: FakeRoot(folders),
    )
    monkeypatch.setattr(pd.DataFrame, "sample", lambda self, n, random_state: self.copy())

    first = preprocessing.preproce()
    second = preprocessing.preproce()

    for first_part, second_part in zip(first, second):
        assert first_part["image_path"].tolist() == second_part["image_path"].tolist()
        assert first_part["label_encoded"].tolist() == second_part["label_encoded"].tolist()

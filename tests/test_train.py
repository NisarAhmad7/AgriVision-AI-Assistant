import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import train


def make_loader():
    # Small synthetic dataset: no PlantVillage download and no full CNN training.
    images = torch.randn(8, 3, 16, 16)
    labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=4)


def test_train_one_epoch_returns_valid_metrics():
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2)).to(train.DEVICE)
    loader = make_loader()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    loss, accuracy = train.train_one_epoch(model, loader, criterion, optimizer)

    assert isinstance(loss, float)
    assert isinstance(accuracy, float)
    assert loss >= 0
    assert 0 <= accuracy <= 100


def test_validate_returns_valid_metrics_without_updating_weights():
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2)).to(train.DEVICE)
    loader = make_loader()
    criterion = nn.CrossEntropyLoss()
    before = [parameter.detach().clone() for parameter in model.parameters()]

    loss, accuracy = train.validate(model, loader, criterion)

    assert isinstance(loss, float)
    assert isinstance(accuracy, float)
    assert loss >= 0
    assert 0 <= accuracy <= 100
    for old, new in zip(before, model.parameters()):
        assert torch.equal(old, new)


def test_train_one_epoch_updates_model_weights():
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2)).to(train.DEVICE)
    loader = make_loader()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    train.train_one_epoch(model, loader, criterion, optimizer)

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )

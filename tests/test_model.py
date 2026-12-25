import torch

from model import PlantCNN


def test_model_output_shape_for_batch():
    model = PlantCNN(num_classes=38)
    model.eval()

    with torch.no_grad():
        output = model(torch.randn(2, 3, 128, 128))

    assert output.shape == (2, 38)


def test_model_supports_custom_number_of_classes():
    model = PlantCNN(num_classes=5)
    model.eval()

    with torch.no_grad():
        output = model(torch.randn(1, 3, 128, 128))

    assert output.shape == (1, 5)


def test_model_output_contains_finite_values():
    model = PlantCNN(num_classes=38)
    model.eval()

    with torch.no_grad():
        output = model(torch.randn(2, 3, 128, 128))

    assert torch.isfinite(output).all()

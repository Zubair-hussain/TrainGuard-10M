"""The network must keep its published size, output shape and trainable layers."""
import torch

from model import TrainGuard


def test_parameter_count():
    assert sum(p.numel() for p in TrainGuard().parameters()) == 1_484_293


def test_output_shape_and_gradients():
    model = TrainGuard()
    output = model(torch.randn(4, 16, 8))
    assert output.shape == (4, 5)
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

import torch

from compression.model import LeNetMNIST


def test_forward_pass_shape():
    model = LeNetMNIST()
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10)

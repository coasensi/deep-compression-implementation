import torch

from compression.model import LeNetMNIST
from compression.pruning import iter_prunable_weights
from compression.quantization import quantize_model_kmeans


def test_quantized_layers_have_bounded_unique_values():
    model = LeNetMNIST()
    k = 4
    q_model = quantize_model_kmeans(model, k=k)

    for _, w in iter_prunable_weights(q_model):
        nonzero = w[w != 0]
        assert torch.unique(nonzero).numel() <= k

import torch

from compression.model import LeNetMNIST
from compression.pruning import (
    apply_masks,
    build_masks,
    compute_sparsity,
    global_magnitude_prune,
)


def test_global_magnitude_prune_hits_target_sparsity():
    model = LeNetMNIST()
    global_magnitude_prune(model, sparsity=0.5)
    assert abs(compute_sparsity(model) - 0.5) < 0.02


def test_apply_masks_rezeroes_pruned_weights():
    model = LeNetMNIST()
    global_magnitude_prune(model, sparsity=0.3)
    masks = build_masks(model)

    module, mask = next(iter(masks.items()))
    pruned_idx = (mask == 0).nonzero()[0]
    idx = tuple(pruned_idx.tolist())

    with torch.no_grad():
        module.weight[idx] = 5.0
    apply_masks(masks)

    assert module.weight[idx].item() == 0.0

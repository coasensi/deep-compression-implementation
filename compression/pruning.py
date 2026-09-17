import copy

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from compression.model import evaluate


def iter_prunable_weights(model):
    """
    Yield (module, weight_tensor) for Conv2d and Linear layers.
    """
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            yield module, module.weight


def compute_global_threshold(model, sparsity: float):
    """
    Compute magnitude threshold so that `sparsity` fraction of weights will be pruned.
    """
    assert 0.0 <= sparsity < 1.0
    all_weights = []
    for _, w in iter_prunable_weights(model):
        all_weights.append(w.detach().abs().view(-1))
    all_weights = torch.cat(all_weights)
    k = int(sparsity * all_weights.numel())
    if k == 0:
        return 0.0
    threshold, _ = torch.kthvalue(all_weights, k)
    return threshold.item()


def global_magnitude_prune(model, sparsity: float):
    """
    In-place global pruning based on weight magnitude.
    Returns the threshold used.
    """
    threshold = compute_global_threshold(model, sparsity)
    with torch.no_grad():
        for module, w in iter_prunable_weights(model):
            mask = (w.abs() >= threshold).float()
            w.mul_(mask)
    return threshold


def compute_sparsity(model):
    total = 0
    zeros = 0
    for _, w in iter_prunable_weights(model):
        total += w.numel()
        zeros += (w == 0).sum().item()
    return zeros / total if total > 0 else 0.0


def compute_layer_sparsity(weight: torch.Tensor) -> float:
    """
    Fraction of zero-valued entries in a single weight tensor.
    """
    total = weight.numel()
    if total == 0:
        return 0.0
    zeros = (weight == 0).sum().item()
    return zeros / total


def build_masks(model):
    """
    Boolean keep-masks for all prunable weights, capturing the current
    nonzero pattern right after pruning. Gradient descent doesn't know a
    weight was pruned, so its gradient is generally nonzero even when the
    weight itself is 0 -- without reapplying these masks after every
    optimizer step, fine-tuning silently un-prunes most of the network.
    """
    return {module: (w != 0).clone() for module, w in iter_prunable_weights(model)}


def apply_masks(masks):
    with torch.no_grad():
        for module, mask in masks.items():
            module.weight.mul_(mask)


def iterative_prune_and_finetune(
    base_model,
    train_loader,
    test_loader,
    device,
    prune_steps=5,
    prune_fraction_each_step=0.1,
    finetune_epochs=1,
    lr=0.001,
):
    model = copy.deepcopy(base_model).to(device)
    history = []

    for step in range(prune_steps):
        sparsity_target = (step + 1) * prune_fraction_each_step
        global_magnitude_prune(model, sparsity=sparsity_target)
        masks = build_masks(model)

        # fine-tune
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(finetune_epochs):
            model.train()
            for x, y in tqdm(train_loader, desc=f"Prune step {step+1}/{prune_steps}, FT epoch {epoch+1}"):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                apply_masks(masks)

        sparsity = compute_sparsity(model)
        val_loss, val_acc = evaluate(model, test_loader, device)
        print(f"[Step {step+1}] sparsity={sparsity:.3f}, val_acc={val_acc*100:.2f}%")
        history.append({"step": step + 1, "sparsity": sparsity, "val_acc": val_acc})

    return model, history

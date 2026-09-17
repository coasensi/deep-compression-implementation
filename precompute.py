import json

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from compression.model import LeNetMNIST, get_mnist_dataloaders, evaluate
from compression.pruning import (
    global_magnitude_prune,
    compute_sparsity,
    compute_layer_sparsity,
    build_masks,
    apply_masks,
)

CHECKPOINT_DIR = "checkpoints"
MANIFEST_PATH = f"{CHECKPOINT_DIR}/manifest.json"

BASELINE_EPOCHS = 5
BASELINE_LR = 0.01

SPARSITY_SCHEDULE = [
    0.09, 0.18, 0.27, 0.36, 0.45, 0.54, 0.63, 0.72, 0.81, 0.90,
    0.93, 0.95, 0.97, 0.98, 0.99, 0.995,
]
FINETUNE_EPOCHS = 1
FINETUNE_LR = 0.001


def per_layer_sparsity(model) -> dict:
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            result[f"{name}.weight"] = compute_layer_sparsity(module.weight)
    return result


def train_one_epoch(model, train_loader, optimizer, criterion, device, desc, masks=None):
    model.train()
    for x, y in tqdm(train_loader, desc=desc):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if masks is not None:
            apply_masks(masks)


def save_checkpoint(model, path, **metadata):
    torch.save({"state_dict": model.state_dict(), **metadata}, path)


def main():
    import os

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, test_loader = get_mnist_dataloaders(batch_size=128)

    manifest = {"checkpoints": []}

    # ---- baseline ----
    torch.manual_seed(0)
    model = LeNetMNIST().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=BASELINE_LR, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, BASELINE_EPOCHS + 1):
        train_one_epoch(model, train_loader, optimizer, criterion, device,
                         desc=f"Baseline epoch {epoch}/{BASELINE_EPOCHS}")

    baseline_loss, baseline_acc = evaluate(model, test_loader, device)
    print(f"Baseline: sparsity=0.0%  val_acc={baseline_acc*100:.2f}%")

    baseline_path = "step_00_baseline.pth"
    save_checkpoint(
        model, f"{CHECKPOINT_DIR}/{baseline_path}",
        sparsity_target=0.0, sparsity_actual=0.0,
        val_acc=baseline_acc, val_loss=baseline_loss,
        prune_step=0, per_layer_sparsity=per_layer_sparsity(model),
    )
    manifest["checkpoints"].append({
        "path": baseline_path, "prune_step": 0,
        "sparsity_target": 0.0, "sparsity_actual": 0.0,
        "val_acc": baseline_acc, "val_loss": baseline_loss,
    })

    # ---- iterative prune + fine-tune ----
    finetune_criterion = nn.CrossEntropyLoss()

    for step, sparsity_target in enumerate(SPARSITY_SCHEDULE):
        global_magnitude_prune(model, sparsity=sparsity_target)
        masks = build_masks(model)

        finetune_optimizer = torch.optim.SGD(model.parameters(), lr=FINETUNE_LR, momentum=0.9)
        for epoch in range(FINETUNE_EPOCHS):
            train_one_epoch(
                model, train_loader, finetune_optimizer, finetune_criterion, device,
                desc=f"Prune step {step + 1}/{len(SPARSITY_SCHEDULE)}, FT epoch {epoch + 1}",
                masks=masks,
            )

        sparsity_actual = compute_sparsity(model)
        val_loss, val_acc = evaluate(model, test_loader, device)
        prune_step = step + 1
        print(f"[Step {prune_step}] sparsity={sparsity_actual:.3f}, val_acc={val_acc*100:.2f}%")

        ckpt_path = f"step_{prune_step:02d}.pth"
        save_checkpoint(
            model, f"{CHECKPOINT_DIR}/{ckpt_path}",
            sparsity_target=sparsity_target, sparsity_actual=sparsity_actual,
            val_acc=val_acc, val_loss=val_loss,
            prune_step=prune_step, per_layer_sparsity=per_layer_sparsity(model),
        )
        manifest["checkpoints"].append({
            "path": ckpt_path, "prune_step": prune_step,
            "sparsity_target": sparsity_target, "sparsity_actual": sparsity_actual,
            "val_acc": val_acc, "val_loss": val_loss,
        })

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved {len(manifest['checkpoints'])} checkpoints and manifest to {CHECKPOINT_DIR}/")


if __name__ == "__main__":
    main()

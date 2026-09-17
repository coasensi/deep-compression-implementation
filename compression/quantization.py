import copy

import torch
from sklearn.cluster import KMeans

from compression.pruning import iter_prunable_weights


def quantize_weight_tensor_kmeans(weight: torch.Tensor, k: int):
    """
    K-means on non-zero weights of a single tensor.
    Returns centroids and indices (same shape as weight, -1 for zeros).
    """
    w = weight.detach().cpu()
    flat = w.view(-1)
    mask_nz = flat != 0
    nz_values = flat[mask_nz].unsqueeze(-1)  # (n_nonzero, 1)

    if nz_values.numel() == 0:
        centroids = torch.zeros(k)
        indices = torch.full_like(flat, fill_value=-1, dtype=torch.long)
        return centroids, indices.view_as(weight)

    k_eff = min(k, nz_values.size(0))  # avoid k > n_samples
    kmeans = KMeans(n_clusters=k_eff, n_init=3, random_state=0)
    kmeans.fit(nz_values.numpy())

    centroids = torch.from_numpy(kmeans.cluster_centers_.squeeze(1))
    labels = torch.from_numpy(kmeans.labels_).long()

    indices = torch.full_like(flat, fill_value=-1, dtype=torch.long)
    indices[mask_nz] = labels
    return centroids, indices.view_as(weight)


def apply_weight_sharing(weight, centroids, indices):
    # move everything to the weight's device
    device = weight.device
    centroids = centroids.to(device)
    indices = indices.to(device)

    w_new = weight.detach().clone()
    flat = w_new.view(-1)
    idx_flat = indices.view(-1)

    mask_nz = idx_flat >= 0
    flat[mask_nz] = centroids[idx_flat[mask_nz]]
    return w_new.view_as(weight)


def quantize_model_kmeans(base_model, k: int):
    """
    Return a copy of the model with k-means weight sharing on each Conv/Linear layer.
    """
    q_model = copy.deepcopy(base_model)

    with torch.no_grad():
        for module, w in iter_prunable_weights(q_model):
            centroids, indices = quantize_weight_tensor_kmeans(w, k)
            w_q = apply_weight_sharing(w, centroids, indices)
            w.copy_(w_q)

    return q_model

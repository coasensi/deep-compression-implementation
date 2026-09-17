import json
import os

import altair as alt
import pandas as pd
import streamlit as st
import torch

from compression.model import LeNetMNIST, get_mnist_dataloaders, evaluate
from compression.quantization import (
    quantize_model_kmeans,
    quantize_weight_tensor_kmeans,
    apply_weight_sharing,
)

MANIFEST_PATH = "checkpoints/manifest.json"
K_SWEEP = [2, 4, 8, 16, 32, 64]

st.set_page_config(page_title="Deep Compression Explorer", layout="wide")


# ---------------- cached loaders ----------------
# Streamlit's cache_data/cache_resource key on function *arguments*, not on
# disk content. precompute.py overwrites manifest.json and the .pth files
# in place under the same names on every rerun, so every cached function
# reading them takes that file's mtime as an explicit argument -- otherwise
# a regenerated checkpoint would keep serving whatever was first cached.

def _mtime(path: str) -> float:
    return os.path.getmtime(path)


@st.cache_data
def load_manifest(mtime: float):
    with open(MANIFEST_PATH) as f:
        return json.load(f)


@st.cache_resource
def load_test_loader():
    _, test_loader = get_mnist_dataloaders(batch_size=256, num_workers=0)
    return test_loader


@st.cache_resource
def load_checkpoint_model(ckpt_path: str, mtime: float):
    ckpt = torch.load(f"checkpoints/{ckpt_path}", map_location="cpu")
    model = LeNetMNIST()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@st.cache_data
def accuracy_at_k(ckpt_path: str, k: int, mtime: float) -> float:
    model, _ = load_checkpoint_model(ckpt_path, mtime)
    q_model = quantize_model_kmeans(model, k)
    test_loader = load_test_loader()
    _, acc = evaluate(q_model, test_loader, torch.device("cpu"))
    return acc


@st.cache_data
def get_layer_quantization(ckpt_path: str, layer_name: str, k: int, mtime: float):
    model, _ = load_checkpoint_model(ckpt_path, mtime)
    weight = dict(model.named_parameters())[layer_name]

    pre_nz = weight.detach().numpy().flatten()
    pre_nz = pre_nz[pre_nz != 0]

    centroids, indices = quantize_weight_tensor_kmeans(weight, k)
    post_full = apply_weight_sharing(weight, centroids, indices).detach().numpy().flatten()
    post_nz = post_full[post_full != 0]

    return pre_nz, post_nz, centroids.numpy()


# ---------------- chart builders ----------------

def sparsity_accuracy_chart(checkpoints: list, current_step: int):
    df = pd.DataFrame(checkpoints)
    current = df[df["prune_step"] == current_step]

    line = alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("sparsity_actual:Q", title="Sparsity", axis=alt.Axis(format="%")),
        y=alt.Y("val_acc:Q", title="Accuracy", axis=alt.Axis(format="%")),
        tooltip=["prune_step", "sparsity_actual", "val_acc"],
    )
    highlight = alt.Chart(current).mark_point(size=200, color="red", filled=True).encode(
        x="sparsity_actual:Q", y="val_acc:Q",
    )
    return (line + highlight).properties(height=300)


def k_accuracy_chart(k_sweep: list, k_accs: list, current_k: int):
    df = pd.DataFrame({"k": k_sweep, "val_acc": k_accs})
    current = df[df["k"] == current_k]

    line = alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("k:Q", title="Clusters (k)", scale=alt.Scale(type="log", base=2)),
        y=alt.Y("val_acc:Q", title="Accuracy", axis=alt.Axis(format="%")),
        tooltip=["k", "val_acc"],
    )
    highlight = alt.Chart(current).mark_point(size=200, color="red", filled=True).encode(
        x="k:Q", y="val_acc:Q",
    )
    return (line + highlight).properties(height=300)


def layer_sparsity_chart(per_layer_sparsity: dict):
    df = pd.DataFrame(
        {"layer": list(per_layer_sparsity.keys()), "sparsity": list(per_layer_sparsity.values())}
    )
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("layer:N", title="Layer", sort=None),
        y=alt.Y("sparsity:Q", title="Sparsity", axis=alt.Axis(format="%")),
        tooltip=["layer", "sparsity"],
    ).properties(height=250)


def weight_histograms(pre_nz, post_nz, centroids):
    pre_chart = alt.Chart(pd.DataFrame({"weight": pre_nz})).mark_bar(opacity=0.7).encode(
        x=alt.X("weight:Q", bin=alt.Bin(maxbins=50), title="Weight value"),
        y=alt.Y("count()", title="Count"),
    ).properties(title="Before quantization", height=250)

    post_chart = alt.Chart(pd.DataFrame({"weight": post_nz})).mark_bar(opacity=0.7, color="orange").encode(
        x=alt.X("weight:Q", bin=alt.Bin(maxbins=50), title="Weight value"),
        y=alt.Y("count()", title="Count"),
    ).properties(title="After quantization", height=250)

    centroid_rules = alt.Chart(pd.DataFrame({"centroid": centroids})).mark_rule(
        color="red", strokeWidth=1.5
    ).encode(x="centroid:Q")

    return pre_chart, post_chart + centroid_rules


# ---------------- app body ----------------

st.title("Deep Compression Explorer")
st.caption("Pruning + k-means weight sharing on a LeNet trained on MNIST — reproducing Han et al. (2015)")

manifest = load_manifest(_mtime(MANIFEST_PATH))
step_options = {c["prune_step"]: c for c in manifest["checkpoints"]}

st.sidebar.header("Compression settings")

step = st.sidebar.select_slider(
    "Pruning step",
    options=sorted(step_options.keys()),
    value=sorted(step_options.keys())[0],
    format_func=lambda s: f"step {s} ({step_options[s]['sparsity_actual']*100:.1f}% sparse)",
)
selected_ckpt = step_options[step]

k = st.sidebar.slider("K-means clusters (k)", min_value=2, max_value=64, value=16, step=1)

ckpt_mtime = _mtime(f"checkpoints/{selected_ckpt['path']}")
model, ckpt = load_checkpoint_model(selected_ckpt["path"], ckpt_mtime)
current_acc_k = accuracy_at_k(selected_ckpt["path"], k, ckpt_mtime)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Sparsity", f"{ckpt['sparsity_actual']*100:.1f}%")
col2.metric("Pruning-only accuracy", f"{ckpt['val_acc']*100:.2f}%")
col3.metric(f"Accuracy @ k={k}", f"{current_acc_k*100:.2f}%",
            delta=f"{(current_acc_k - ckpt['val_acc'])*100:+.2f}pp")
col4.metric("Bits/weight (est.)", f"{max(1, (k - 1).bit_length())}")

st.subheader("Accuracy vs. sparsity (pruning only, no quantization)")
st.altair_chart(sparsity_accuracy_chart(manifest["checkpoints"], step), use_container_width=True)

st.subheader(f"Accuracy vs. k, at {ckpt['sparsity_actual']*100:.1f}% sparsity")
k_accs = [accuracy_at_k(selected_ckpt["path"], kk, ckpt_mtime) for kk in K_SWEEP]
st.altair_chart(k_accuracy_chart(K_SWEEP, k_accs, k), use_container_width=True)

st.subheader("Per-layer sparsity")
layer_sparsity = ckpt.get("per_layer_sparsity", {})
st.altair_chart(layer_sparsity_chart(layer_sparsity), use_container_width=True)

st.subheader("Weight distribution: before vs. after quantization")
layer_name = st.selectbox("Layer", list(layer_sparsity.keys()))
pre_nz, post_nz, centroids = get_layer_quantization(selected_ckpt["path"], layer_name, k, ckpt_mtime)

col_a, col_b = st.columns(2)
pre_chart, post_chart = weight_histograms(pre_nz, post_nz, centroids)
col_a.altair_chart(pre_chart, use_container_width=True)
col_b.altair_chart(post_chart, use_container_width=True)

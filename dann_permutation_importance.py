#!/usr/bin/env python3
"""
Permutation-importance analysis for cross-tissue DANN hypoxia prediction.

Purpose
-------
Given a trained DANN output directory containing:
    model.pt
    scaler.pkl
    selected_hvgs.csv
    tissue_mapping.json
and the original expression matrix, compute gene-level permutation importance
for cross-tissue transfer prediction.

For each target tissue:
    baseline AUROC = AUROC using the original expression matrix
    permuted AUROC = AUROC after shuffling one gene across cells
    importance = baseline AUROC - mean(permuted AUROC)

Large positive values indicate genes whose disruption reduces cross-tissue
hypoxia prediction.

Example
-------
python dann_permutation_importance.py \
    --input expression_matrix.tsv \
    --model_dir dann_neuron_to_muscle_intestine_full \
    --source neuron \
    --targets muscle intestine \
    --outdir permutation_importance_neuron_source \
    --n_repeats 5 \
    --top_k 100

Notes
-----
- Use this on the full-data DANN runs for gene discovery.
- For speed, start with --n_repeats 3 and optionally --max_eval_cells 5000.
- For final analysis, use all cells if runtime allows.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Metadata parsing
# -----------------------------

def parse_metadata(cell_id: str):
    tissue = cell_id.split("_")[0]
    status = int(cell_id.split("_")[-1])
    if status not in (0, 1):
        raise ValueError(f"Expected final cell suffix _0 or _1, got status={status} for {cell_id}")
    return tissue, status


def load_expression_matrix(path):
    df = pd.read_csv(path, sep=None, engine="python")
    cell_col = df.columns[0]
    cell_ids = df[cell_col].astype(str).values
    genes = np.array(df.columns[1:].astype(str))
    X = df.iloc[:, 1:].values.astype(np.float32)

    tissues, labels = [], []
    for cell in cell_ids:
        t, y = parse_metadata(cell)
        tissues.append(t)
        labels.append(y)

    meta = pd.DataFrame({
        "cell": cell_ids,
        "tissue": tissues,
        "status": labels,
    })
    return X, meta, genes


# -----------------------------
# Model definition
# Compatible with your DANN save-output script.
# -----------------------------

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


class DANN(nn.Module):
    def __init__(self, n_genes, n_tissues, latent_dim=64, dropout=0.3):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(n_genes, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, latent_dim),
            nn.ReLU(),
        )

        self.hypoxia_head = nn.Linear(latent_dim, 1)

        self.tissue_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_tissues),
        )

    def forward(self, x, lambd=1.0):
        z = self.encoder(x)
        hypoxia_logits = self.hypoxia_head(z).squeeze(1)
        tissue_logits = self.tissue_head(grad_reverse(z, lambd))
        return hypoxia_logits, tissue_logits, z


class ExpressionDataset(Dataset):
    def __init__(self, X):
        self.X = torch.tensor(X, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx]


def predict_prob(model, X, batch_size=1024, device="cpu"):
    loader = DataLoader(ExpressionDataset(X), batch_size=batch_size, shuffle=False)
    probs = []

    model.eval()
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            out = model(xb, lambd=0.0)
            logits = out[0]  # compatible whether forward returns 2 or 3 values
            p = torch.sigmoid(logits).detach().cpu().numpy()
            probs.append(p)

    return np.concatenate(probs)


def load_hvg_genes(model_dir):
    hvg_path = model_dir / "selected_hvgs.csv"
    if not hvg_path.exists():
        raise FileNotFoundError(f"Cannot find {hvg_path}")

    hvg_df = pd.read_csv(hvg_path)

    if "gene" in hvg_df.columns:
        return hvg_df["gene"].astype(str).tolist()

    # fallback if file has a single unnamed column
    return hvg_df.iloc[:, 0].astype(str).tolist()


def load_model(model_dir, device):
    model_path = model_dir / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Cannot find {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    # Newer save-output script stores a checkpoint dictionary.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        n_genes = int(checkpoint["n_genes"])
        n_tissues = int(checkpoint["n_tissues"])
        latent_dim = int(checkpoint.get("latent_dim", 64))
        dropout = float(checkpoint.get("dropout", 0.3))

    # Fallback: raw state_dict only.
    else:
        state_dict = checkpoint
        # infer dimensions
        n_genes = state_dict["encoder.0.weight"].shape[1]
        n_tissues = state_dict["tissue_head.2.weight"].shape[0]
        latent_dim = state_dict["hypoxia_head.weight"].shape[1]
        dropout = 0.3

    model = DANN(
        n_genes=n_genes,
        n_tissues=n_tissues,
        latent_dim=latent_dim,
        dropout=dropout,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()
    return model


def subsample_for_speed(X, y, cell_ids, max_eval_cells, seed):
    if max_eval_cells <= 0 or X.shape[0] <= max_eval_cells:
        return X, y, cell_ids

    rng = np.random.default_rng(seed)
    selected = []

    # stratified subsampling by class if possible
    for status in [0, 1]:
        idx = np.where(y == status)[0]
        n_take = min(len(idx), max_eval_cells // 2)
        if n_take > 0:
            selected.extend(rng.choice(idx, size=n_take, replace=False).tolist())

    # if odd max or class imbalance left room, fill remaining randomly
    selected = np.array(selected, dtype=int)
    if len(selected) < max_eval_cells:
        remaining = np.setdiff1d(np.arange(len(y)), selected)
        n_extra = min(max_eval_cells - len(selected), len(remaining))
        if n_extra > 0:
            selected = np.concatenate([
                selected,
                rng.choice(remaining, size=n_extra, replace=False)
            ])

    selected = np.sort(selected)
    return X[selected], y[selected], cell_ids[selected]


def permutation_importance_for_target(
    model,
    X_scaled,
    y,
    cell_ids,
    gene_names,
    target,
    outdir,
    n_repeats=30,
    batch_size=1024,
    seed=1,
    device="cpu",
):
    rng = np.random.default_rng(seed)

    baseline_prob = predict_prob(model, X_scaled, batch_size=batch_size, device=device)
    baseline_auroc = roc_auc_score(y, baseline_prob)

    rows = []
    n_cells, n_genes = X_scaled.shape

    for j, gene in enumerate(gene_names):
        perm_aurocs = []

        for r in range(n_repeats):
            X_perm = X_scaled.copy()
            perm_idx = rng.permutation(n_cells)
            X_perm[:, j] = X_perm[perm_idx, j]

            prob = predict_prob(model, X_perm, batch_size=batch_size, device=device)
            auc = roc_auc_score(y, prob)
            perm_aurocs.append(auc)

        perm_aurocs = np.array(perm_aurocs, dtype=float)
        rows.append({
            "target_tissue": target,
            "gene": gene,
            "baseline_AUROC": baseline_auroc,
            "permuted_AUROC_mean": float(np.mean(perm_aurocs)),
            "permuted_AUROC_sd": float(np.std(perm_aurocs, ddof=1)) if n_repeats > 1 else 0.0,
            "importance_AUROC_drop": float(baseline_auroc - np.mean(perm_aurocs)),
            "n_repeats": n_repeats,
            "n_cells": n_cells,
            "n_WT_0": int(np.sum(y == 0)),
            "n_egl9_1": int(np.sum(y == 1)),
        })

        if (j + 1) % 100 == 0 or (j + 1) == n_genes:
            print(f"[{target}] processed {j + 1}/{n_genes} genes")

    imp_df = pd.DataFrame(rows).sort_values("importance_AUROC_drop", ascending=False)

    out_csv = outdir / f"permutation_importance_{target}.csv"
    imp_df.to_csv(out_csv, index=False)

    # Save baseline predictions too for QC.
    pred_df = pd.DataFrame({
        "cell": cell_ids,
        "target_tissue": target,
        "true_status": y,
        "prob_egl9_1": baseline_prob,
    })
    pred_df.to_csv(outdir / f"baseline_predictions_{target}.csv", index=False)

    print(f"[{target}] baseline AUROC = {baseline_auroc:.4f}")
    print(f"[{target}] saved {out_csv}")
    return imp_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Original expression matrix CSV/TSV")
    parser.add_argument("--model_dir", required=True, help="DANN output directory with model.pt/scaler.pkl/selected_hvgs.csv")
    parser.add_argument("--source", required=True, help="Source tissue used for the trained DANN model")
    parser.add_argument("--targets", nargs="+", required=True, help="Target tissues to compute permutation importance")
    parser.add_argument("--outdir", default="dann_permutation_importance", help="Output directory")
    parser.add_argument("--n_repeats", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--max_eval_cells", type=int, default=0,
                        help="Optional stratified subsample of target cells for speed; 0 means use all cells")
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load saved objects.
    model = load_model(model_dir, device=device)

    scaler_path = model_dir / "scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError(f"Cannot find {scaler_path}")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    hvg_genes = load_hvg_genes(model_dir)
    print(f"Loaded {len(hvg_genes)} selected HVGs")

    # Load expression matrix.
    X_all, meta, all_genes = load_expression_matrix(args.input)
    gene_to_idx = {g: i for i, g in enumerate(all_genes)}

    missing = [g for g in hvg_genes if g not in gene_to_idx]
    if missing:
        raise ValueError(
            f"{len(missing)} selected HVGs were not found in the input expression matrix. "
            f"First missing genes: {missing[:10]}"
        )

    hvg_idx = [gene_to_idx[g] for g in hvg_genes]
    X_hvg = X_all[:, hvg_idx]

    # Use the scaler fitted during DANN training.
    X_scaled_all = scaler.transform(X_hvg).astype(np.float32)

    all_results = []

    for target in args.targets:
        target = target.lower()
        mask = meta["tissue"].astype(str).str.lower().values == target
        if not np.any(mask):
            raise ValueError(f"No cells found for target tissue: {target}")

        X_target = X_scaled_all[mask]
        y_target = meta.loc[mask, "status"].values.astype(int)
        cells_target = meta.loc[mask, "cell"].values.astype(str)

        X_target, y_target, cells_target = subsample_for_speed(
            X_target, y_target, cells_target,
            max_eval_cells=args.max_eval_cells,
            seed=args.seed,
        )

        if len(np.unique(y_target)) != 2:
            raise ValueError(f"Target {target} does not contain both WT and egl-9 labels.")

        imp_df = permutation_importance_for_target(
            model=model,
            X_scaled=X_target,
            y=y_target,
            cell_ids=cells_target,
            gene_names=hvg_genes,
            target=target,
            outdir=outdir,
            n_repeats=args.n_repeats,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
        )

        imp_df.insert(0, "source_tissue", args.source.lower())
        all_results.append(imp_df)

        top_csv = outdir / f"top{args.top_k}_genes_{args.source.lower()}_to_{target}.csv"
        imp_df.head(args.top_k).to_csv(top_csv, index=False)
        print(f"[{target}] saved top genes: {top_csv}")

    combined = pd.concat(all_results, axis=0, ignore_index=True)
    combined.to_csv(outdir / "permutation_importance_all_targets.csv", index=False)

    # Shared/transferable candidates: summarize genes across targets by average rank/drop.
    combined["rank_within_target"] = combined.groupby("target_tissue")["importance_AUROC_drop"].rank(
        ascending=False, method="average"
    )

    shared = (
        combined.groupby(["source_tissue", "gene"], as_index=False)
        .agg(
            mean_importance_AUROC_drop=("importance_AUROC_drop", "mean"),
            min_importance_AUROC_drop=("importance_AUROC_drop", "min"),
            mean_rank=("rank_within_target", "mean"),
            best_rank=("rank_within_target", "min"),
            n_targets=("target_tissue", "nunique"),
        )
        .sort_values(["mean_rank", "mean_importance_AUROC_drop"], ascending=[True, False])
    )

    shared.to_csv(outdir / f"shared_transferable_gene_summary_{args.source.lower()}.csv", index=False)

    print("\nDone.")
    print(f"Combined results: {outdir / 'permutation_importance_all_targets.csv'}")
    print(f"Shared gene summary: {outdir / f'shared_transferable_gene_summary_{args.source.lower()}.csv'}")


if __name__ == "__main__":
    main()

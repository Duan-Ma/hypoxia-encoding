#!/usr/bin/env python3
"""
Cross-tissue domain-adversarial neural network for single-cell hypoxia prediction.

Input format:
    First column: cell identifier, e.g. neuron_AAACCCAAGCCGATCC-1_1_0
    Remaining columns: genes
    Final suffix _0 = WT, _1 = egl-9/hypoxia-like state
    Tissue is parsed from the prefix before the first underscore.

Example:
    python cross_tissue_dann_save_outputs.py \
        --input expression_matrix.tsv \
        --source intestine \
        --targets neuron muscle \
        --outdir dann_intestine_to_neuron_muscle

Outputs saved:
    metrics_summary.csv
    training_log.csv
    predictions_<tissue>.csv
    latent_embeddings.csv
    selected_hvgs.csv
    model.pt
    scaler.pkl
    tissue_mapping.json
    auroc_barplot.pdf
    latent_pca.pdf
"""

import argparse
import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# -----------------------------
# Metadata parsing
# -----------------------------

def parse_metadata(cell_id: str):
    """Parse tissue and binary status from cell ID."""
    tissue = cell_id.split("_")[0]
    try:
        status = int(cell_id.split("_")[-1])
    except Exception as exc:
        raise ValueError(
            f"Could not parse status from cell ID: {cell_id}. "
            "Expected final suffix _0 or _1."
        ) from exc

    if status not in [0, 1]:
        raise ValueError(
            f"Parsed status {status} from {cell_id}, but expected 0 or 1."
        )
    return tissue, status


# -----------------------------
# Gradient reversal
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


# -----------------------------
# Dataset and model
# -----------------------------

class SingleCellDataset(Dataset):
    def __init__(self, X, y, tissue, cell_ids=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.tissue = torch.tensor(tissue, dtype=torch.long)
        self.cell_ids = cell_ids

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.tissue[idx]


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


# -----------------------------
# Data loading and preprocessing
# -----------------------------

def load_matrix(path):
    df = pd.read_csv(path, sep=None, engine="python")
    if df.shape[1] < 3:
        raise ValueError("Input file must contain a cell column and at least two gene columns.")

    cell_col = df.columns[0]
    cell_ids = df[cell_col].astype(str).values
    genes = np.array(df.columns[1:].astype(str))
    X = df.iloc[:, 1:].values.astype(np.float32)

    tissues, labels = [], []
    for c in cell_ids:
        t, y = parse_metadata(c)
        tissues.append(t)
        labels.append(y)

    meta = pd.DataFrame({
        "cell": cell_ids,
        "tissue": tissues,
        "status": labels,
    })

    return X, meta, genes


def select_hvgs(X, genes, n_hvg):
    n_hvg = min(n_hvg, X.shape[1])
    variances = np.var(X, axis=0)
    idx = np.argsort(variances)[::-1][:n_hvg]
    hvg_df = pd.DataFrame({
        "gene": genes[idx],
        "variance": variances[idx],
        "original_column_index": idx,
    })
    return idx, hvg_df


# -----------------------------
# Evaluation and extraction
# -----------------------------

def predict_loader(model, loader, device):
    model.eval()
    probs, ys, tissues, latents = [], [], [], []

    with torch.no_grad():
        for X, y, tissue in loader:
            X = X.to(device)
            logits, _, z = model(X, lambd=0.0)
            p = torch.sigmoid(logits).detach().cpu().numpy()
            probs.append(p)
            ys.append(y.numpy())
            tissues.append(tissue.numpy())
            latents.append(z.detach().cpu().numpy())

    probs = np.concatenate(probs)
    ys = np.concatenate(ys).astype(int)
    tissues = np.concatenate(tissues).astype(int)
    latents = np.concatenate(latents)
    preds = (probs >= 0.5).astype(int)

    return probs, preds, ys, tissues, latents


def compute_metrics(y_true, prob, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "n_cells": int(len(y_true)),
        "n_WT_0": int(np.sum(y_true == 0)),
        "n_egl9_1": int(np.sum(y_true == 1)),
        "AUROC": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) == 2 else np.nan,
        "AUPRC": float(average_precision_score(y_true, prob)) if len(np.unique(y_true)) == 2 else np.nan,
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    return out


def make_loader(X, y, t, batch_size, shuffle=False):
    return DataLoader(
        SingleCellDataset(X, y, t),
        batch_size=batch_size,
        shuffle=shuffle,
    )


# -----------------------------
# Plotting
# -----------------------------

def plot_auroc(metrics_df, outpath):
    df = metrics_df.copy()
    df = df[df["split"].isin(["source_validation", "target"])]

    labels = df["comparison"].tolist()
    values = df["AUROC"].values

    plt.figure(figsize=(max(6, len(labels) * 1.5), 4))
    plt.bar(labels, values)
    plt.ylabel("AUROC")
    plt.ylim(0, 1.0)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_latent_pca(latent_df, outpath):
    latent_cols = [c for c in latent_df.columns if c.startswith("latent_")]
    if len(latent_cols) < 2 or latent_df.shape[0] < 3:
        return

    Xz = latent_df[latent_cols].values
    pca = PCA(n_components=2, random_state=1)
    coords = pca.fit_transform(Xz)

    plot_df = latent_df.copy()
    plot_df["PC1"] = coords[:, 0]
    plot_df["PC2"] = coords[:, 1]

    plt.figure(figsize=(6, 5))
    for tissue in sorted(plot_df["tissue"].unique()):
        sub = plot_df[plot_df["tissue"] == tissue]
        plt.scatter(sub["PC1"], sub["PC2"], s=4, alpha=0.5, label=tissue)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
    plt.legend(markerscale=3, frameon=False)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Expression matrix CSV/TSV")
    parser.add_argument("--source", required=True, help="Training tissue, e.g. intestine")
    parser.add_argument("--targets", nargs="+", required=True, help="Target tissues, e.g. neuron muscle")
    parser.add_argument("--outdir", default=None, help="Output directory")
    parser.add_argument("--n_hvg", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_adv", type=float, default=0.5)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max_cells_per_tissue", type=int, default=0,
                        help="Optional random downsampling per tissue; 0 means use all cells. Not genotype-balanced.")
    parser.add_argument("--max_cells_per_tissue_genotype", type=int, default=0,
                        help=(
                            "Optional random downsampling within each tissue x genotype group; "
                            "0 means disabled. For example, use 500 to sample up to "
                            "500 WT and 500 egl-9 cells per tissue."
                        ))
    args = parser.parse_args()

    if args.outdir is None:
        args.outdir = f"dann_{args.source}_to_{'_'.join(args.targets)}"
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    with open(outdir / "run_parameters.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print("Loading data...")
    X, meta, genes = load_matrix(args.input)

    keep_tissues = [args.source] + args.targets
    keep = meta["tissue"].isin(keep_tissues).values
    X = X[keep]
    meta = meta.loc[keep].reset_index(drop=True)

    missing = sorted(set(keep_tissues) - set(meta["tissue"].unique()))
    if missing:
        raise ValueError(f"These requested tissues were not found in the data: {missing}")

    # Optional downsampling.
    # Prefer --max_cells_per_tissue_genotype for reviewer-facing balanced controls,
    # because it preserves WT/egl-9 representation within each tissue as much as possible.
    if args.max_cells_per_tissue_genotype and args.max_cells_per_tissue_genotype > 0:
        selected_indices = []
        rng = np.random.default_rng(args.seed)
        for tissue in keep_tissues:
            for status in [0, 1]:
                idx = np.where(
                    (meta["tissue"].values == tissue) &
                    (meta["status"].values == status)
                )[0]

                if len(idx) == 0:
                    warnings.warn(
                        f"No cells found for tissue={tissue}, status={status}; "
                        "this group will be absent from the downsampled data."
                    )
                    continue

                if len(idx) > args.max_cells_per_tissue_genotype:
                    idx = rng.choice(
                        idx,
                        size=args.max_cells_per_tissue_genotype,
                        replace=False,
                    )

                selected_indices.extend(idx.tolist())

        selected_indices = np.array(sorted(selected_indices))
        X = X[selected_indices]
        meta = meta.iloc[selected_indices].reset_index(drop=True)

    elif args.max_cells_per_tissue and args.max_cells_per_tissue > 0:
        selected_indices = []
        rng = np.random.default_rng(args.seed)
        for tissue in keep_tissues:
            idx = np.where(meta["tissue"].values == tissue)[0]
            if len(idx) > args.max_cells_per_tissue:
                idx = rng.choice(idx, size=args.max_cells_per_tissue, replace=False)
            selected_indices.extend(idx.tolist())
        selected_indices = np.array(sorted(selected_indices))
        X = X[selected_indices]
        meta = meta.iloc[selected_indices].reset_index(drop=True)

    downsample_summary = (
        meta.groupby(["tissue", "status"])
        .size()
        .reset_index(name="n_cells")
        .sort_values(["tissue", "status"])
    )
    downsample_summary.to_csv(outdir / "downsample_summary.csv", index=False)
    print("\nCells used after optional downsampling:")
    print(downsample_summary.to_string(index=False))

    meta.to_csv(outdir / "cell_metadata_used.csv", index=False)

    print("Selecting highly variable genes...")
    hvg_idx, hvg_df = select_hvgs(X, genes, args.n_hvg)
    hvg_df.to_csv(outdir / "selected_hvgs.csv", index=False)
    X = X[:, hvg_idx]

    tissue_names = sorted(meta["tissue"].unique())
    tissue_to_id = {t: i for i, t in enumerate(tissue_names)}
    id_to_tissue = {i: t for t, i in tissue_to_id.items()}

    with open(outdir / "tissue_mapping.json", "w") as f:
        json.dump({"tissue_to_id": tissue_to_id, "id_to_tissue": id_to_tissue}, f, indent=2)

    tissue_ids = meta["tissue"].map(tissue_to_id).values

    source_mask = meta["tissue"].values == args.source
    X_source = X[source_mask]
    y_source = meta.loc[source_mask, "status"].values
    t_source = tissue_ids[source_mask]
    cells_source = meta.loc[source_mask, "cell"].values

    X_train, X_val, y_train, y_val, t_train, t_val, cells_train, cells_val = train_test_split(
        X_source,
        y_source,
        t_source,
        cells_source,
        test_size=args.test_size,
        stratify=y_source,
        random_state=args.seed,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_all_scaled = scaler.transform(X)

    with open(outdir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    source_train_loader = make_loader(X_train_scaled, y_train, t_train, args.batch_size, shuffle=True)
    domain_loader = make_loader(X_all_scaled, meta["status"].values, tissue_ids, args.batch_size, shuffle=True)
    val_loader = make_loader(X_val_scaled, y_val, t_val, args.batch_size, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = DANN(
        n_genes=X.shape[1],
        n_tissues=len(tissue_names),
        latent_dim=args.latent_dim,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    hypoxia_loss_fn = nn.BCEWithLogitsLoss()
    tissue_loss_fn = nn.CrossEntropyLoss()

    training_rows = []
    best_val_auroc = -np.inf
    best_state = None

    print("Training model...")
    domain_iter = iter(domain_loader)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_hypoxia_loss = 0.0
        total_tissue_loss = 0.0
        n_batches = 0

        for Xs, ys, ts in source_train_loader:
            try:
                Xd, yd, td = next(domain_iter)
            except StopIteration:
                domain_iter = iter(domain_loader)
                Xd, yd, td = next(domain_iter)

            Xs = Xs.to(device)
            ys = ys.to(device)
            Xd = Xd.to(device)
            td = td.to(device)

            hypoxia_logits, _, _ = model(Xs, lambd=args.lambda_adv)
            _, tissue_logits, _ = model(Xd, lambd=args.lambda_adv)

            loss_hypoxia = hypoxia_loss_fn(hypoxia_logits, ys)
            loss_tissue = tissue_loss_fn(tissue_logits, td)
            loss = loss_hypoxia + loss_tissue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_hypoxia_loss += loss_hypoxia.item()
            total_tissue_loss += loss_tissue.item()
            n_batches += 1

        val_prob, val_pred, val_true, _, _ = predict_loader(model, val_loader, device)
        val_metrics = compute_metrics(val_true, val_prob, val_pred)

        row = {
            "epoch": epoch + 1,
            "total_loss": total_loss / max(n_batches, 1),
            "hypoxia_loss": total_hypoxia_loss / max(n_batches, 1),
            "tissue_loss": total_tissue_loss / max(n_batches, 1),
            "source_val_AUROC": val_metrics["AUROC"],
            "source_val_AUPRC": val_metrics["AUPRC"],
            "source_val_accuracy": val_metrics["Accuracy"],
            "source_val_balanced_accuracy": val_metrics["Balanced_accuracy"],
        }
        training_rows.append(row)

        if val_metrics["AUROC"] > best_val_auroc:
            best_val_auroc = val_metrics["AUROC"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch + 1:03d} | "
            f"loss={row['total_loss']:.4f} | "
            f"source-val AUROC={row['source_val_AUROC']:.3f} | "
            f"source-val bal-acc={row['source_val_balanced_accuracy']:.3f}"
        )

    training_df = pd.DataFrame(training_rows)
    training_df.to_csv(outdir / "training_log.csv", index=False)

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save({
        "model_state_dict": model.state_dict(),
        "n_genes": X.shape[1],
        "n_tissues": len(tissue_names),
        "latent_dim": args.latent_dim,
        "dropout": args.dropout,
        "genes": hvg_df["gene"].tolist(),
        "tissue_to_id": tissue_to_id,
        "parameters": vars(args),
    }, outdir / "model.pt")

    # Save source validation predictions.
    val_prob, val_pred, val_true, _, val_latent = predict_loader(model, val_loader, device)
    val_pred_df = pd.DataFrame({
        "cell": cells_val,
        "tissue": args.source,
        "true_status": val_true,
        "predicted_status": val_pred,
        "prob_egl9_1": val_prob,
        "split": "source_validation",
    })
    val_pred_df.to_csv(outdir / f"predictions_{args.source}_validation.csv", index=False)

    metrics_rows = []
    metrics = compute_metrics(val_true, val_prob, val_pred)
    metrics.update({
        "source": args.source,
        "test_tissue": args.source,
        "comparison": f"{args.source} validation",
        "split": "source_validation",
    })
    metrics_rows.append(metrics)

    # Save target predictions.
    all_prediction_dfs = [val_pred_df]
    latent_rows = []

    # Add validation latents.
    for i, cell in enumerate(cells_val):
        row = {
            "cell": cell,
            "tissue": args.source,
            "true_status": int(val_true[i]),
            "predicted_status": int(val_pred[i]),
            "prob_egl9_1": float(val_prob[i]),
            "split": "source_validation",
        }
        for j in range(val_latent.shape[1]):
            row[f"latent_{j+1}"] = float(val_latent[i, j])
        latent_rows.append(row)

    for target in args.targets:
        mask = meta["tissue"].values == target
        Xt = X_all_scaled[mask]
        yt = meta.loc[mask, "status"].values
        tt = tissue_ids[mask]
        cells_t = meta.loc[mask, "cell"].values

        loader = make_loader(Xt, yt, tt, args.batch_size, shuffle=False)
        prob, pred, true, _, latent = predict_loader(model, loader, device)

        pred_df = pd.DataFrame({
            "cell": cells_t,
            "tissue": target,
            "true_status": true,
            "predicted_status": pred,
            "prob_egl9_1": prob,
            "split": "target",
        })
        pred_df.to_csv(outdir / f"predictions_{target}.csv", index=False)
        all_prediction_dfs.append(pred_df)

        metrics = compute_metrics(true, prob, pred)
        metrics.update({
            "source": args.source,
            "test_tissue": target,
            "comparison": f"{args.source} to {target}",
            "split": "target",
        })
        metrics_rows.append(metrics)

        for i, cell in enumerate(cells_t):
            row = {
                "cell": cell,
                "tissue": target,
                "true_status": int(true[i]),
                "predicted_status": int(pred[i]),
                "prob_egl9_1": float(prob[i]),
                "split": "target",
            }
            for j in range(latent.shape[1]):
                row[f"latent_{j+1}"] = float(latent[i, j])
            latent_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df = metrics_df[[
        "source", "test_tissue", "comparison", "split",
        "n_cells", "n_WT_0", "n_egl9_1",
        "AUROC", "AUPRC", "Accuracy", "Balanced_accuracy",
        "TN", "FP", "FN", "TP",
    ]]
    metrics_df.to_csv(outdir / "metrics_summary.csv", index=False)

    pd.concat(all_prediction_dfs, axis=0).to_csv(outdir / "all_predictions.csv", index=False)

    latent_df = pd.DataFrame(latent_rows)
    latent_df.to_csv(outdir / "latent_embeddings.csv", index=False)

    # Basic plots.
    plot_auroc(metrics_df, outdir / "auroc_barplot.pdf")
    plot_latent_pca(latent_df, outdir / "latent_pca.pdf")

    print("\nSaved outputs to:", outdir.resolve())
    print("\nMetrics summary:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()

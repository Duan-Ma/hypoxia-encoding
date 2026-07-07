# GPU-accelerated ML script
# Uses:
#   - PyTorch for linear regression, ElasticNet, neural net, and KNN
#   - XGBoost GPU for Gradient Boosting + RF-like + ExtraTrees-like
#
# All heavy model training / inference is on GPU when CUDA is available.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import warnings

warnings.filterwarnings('ignore')

import argparse
from pathlib import Path

# sklearn
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score
)

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# XGBoost GPU
from xgboost import XGBRegressor

print("Imports complete. Using GPU-aware libraries (PyTorch, XGBoost).")


# =============================================================================
# Data loading
# =============================================================================

def load_data(datpath):
    """Load single cell normalized data and hypoxia labels"""
    raw = pd.read_csv(datpath,index_col=0,sep="\t")
    norm = raw.T

    # Normalize cell names
    norm.index = [idx.replace("-", "_") for idx in norm.index]

    # Parse hypoxia status from cell names: 'xxx_1_0' -> last number represents hypoxia label
    hypoxia_labels = {}
    for sample in norm.index:
        match = re.search(r"_(\d+)$", sample)
        if match:
            hypoxia_labels[sample] = float(match.group(1))

    labels = pd.Series(hypoxia_labels).reindex(norm.index)

    #remove the cells that do not have valid hypoxia labels
    valid = labels.notna()
    norm = norm.loc[valid]
    labels = labels.loc[valid]

    return norm, labels

def select_genes(expDat, min_exp=0.1, fold_change=3):
    """Select genes based on expression level and fold change criteria."""
    eps = 0.001

    # keep genes with sufficiently high max expression
    high_expr = expDat.max() > min_exp

    # fold-change between max and min (clamped to eps)
    min_vals = expDat.min()
    min_vals[min_vals < eps] = eps
    fold_changes = expDat.max() / min_vals
    high_fold = fold_changes > fold_change

    selected = high_expr & high_fold
    return expDat.loc[:, selected]

def preprocess_data(X, transform="log"):
    X_transformed = X.copy()
    if transform == "log":
        X_transformed = np.log2(X_transformed + 1)
    elif transform == "sqrt":
        X_transformed = np.sqrt(X_transformed)
    elif transform == "rank":
        X_transformed = X_transformed.rank(axis=0)
    return X_transformed

def _safe_tag(name):
    import re as _re
    return _re.sub(r"[^A-Za-z0-9_\-]", "_", name)

def _print_top(df, col, k=10):
    top = df.sort_values(col, ascending=False).head(k)
    print(top.to_string(index=False))

class TorchRegressor:
    """
    Generic PyTorch regressor with optional hidden layers and L1/L2 penalties.
    - hidden_dims=None  -> pure linear model (like LinearRegression/Ridge/Lasso/etc.)
    - hidden_dims=(...) -> MLP
    """

    def __init__(
        self,
        hidden_dims=None,
        lr=1e-3,
        epochs=150,
        batch_size=256,
        l1=0.0,
        l2=0.0,
        random_state=42,
        verbose=False,
    ):
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l1 = l1
        self.l2 = l2
        self.random_state = random_state
        self.verbose = verbose
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_ = None

    def _build_model(self, input_dim):
        layers = []
        in_dim = input_dim
        if self.hidden_dims is not None:
            for h in self.hidden_dims:
                layers.append(nn.Linear(in_dim, h))
                layers.append(nn.ReLU())
                in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        n_samples, n_features = X.shape

        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)

        self.model_ = self._build_model(n_features).to(self.device_)
        optimizer = optim.Adam(self.model_.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        X_tensor = torch.from_numpy(X).to(self.device_)
        y_tensor = torch.from_numpy(y).to(self.device_)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        for epoch in range(self.epochs):
            self.model_.train()
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = self.model_(xb).squeeze(-1)
                mse_loss = criterion(preds, yb)

                l1_penalty = 0.0
                l2_penalty = 0.0
                if self.l1 > 0.0 or self.l2 > 0.0:
                    for p in self.model_.parameters():
                        if p.requires_grad:
                            if self.l1 > 0.0:
                                l1_penalty = l1_penalty + torch.sum(torch.abs(p))
                            if self.l2 > 0.0:
                                l2_penalty = l2_penalty + torch.sum(p ** 2)

                loss = mse_loss + self.l1 * l1_penalty + self.l2 * l2_penalty
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.size(0)

            if self.verbose and ((epoch + 1) % 20 == 0 or epoch == 1):
                print(
                    f"    [TorchRegressor] Epoch {epoch+1}/{self.epochs}, "
                    f"Loss={epoch_loss / n_samples:.4f}"
                )

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X).to(self.device_)
            preds = self.model_(X_tensor).squeeze(-1).cpu().numpy()
        return preds

class TorchKNNRegressor:
    """
    Brute-force KNN implemented in PyTorch on GPU.
    Stores training data and uses squared Euclidean distance.
    """

    def __init__(self, n_neighbors=5, batch_size=512):
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        self.X_train_ = torch.from_numpy(X).to(self.device_)
        self.y_train_ = torch.from_numpy(y).to(self.device_)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        X_test = torch.from_numpy(X).to(self.device_)
        n_test = X_test.shape[0]
        n_train = self.X_train_.shape[0]
        k = min(self.n_neighbors, n_train)

        y_pred = torch.empty(n_test, device=self.device_)

        for start in range(0, n_test, self.batch_size):
            end = min(start + self.batch_size, n_test)
            xb = X_test[start:end]

            xb_norm = (xb ** 2).sum(dim=1, keepdim=True)
            train_norm = (self.X_train_ ** 2).sum(dim=1).unsqueeze(0)
            dist = xb_norm + train_norm - 2.0 * xb @ self.X_train_.T

            _, idx = torch.topk(dist, k=k, largest=False, dim=1)
            neigh_y = self.y_train_[idx]
            y_batch = neigh_y.mean(dim=1)
            y_pred[start:end] = y_batch

        return y_pred.cpu().numpy()

# =============================================================================
# Model factory dictionary (all GPU-backed)
# =============================================================================

# We approximate regularization for linear models:
#   Ridge(alpha=1.0)   -> l2 penalty
#   Lasso(alpha=0.1)   -> l1 penalty
#   ElasticNet(alpha=0.1, l1_ratio=0.5) -> l1=0.05, l2=0.05

models = {
    # PyTorch linear / elastic / NN
    "Linear Regression": lambda: TorchRegressor(
        hidden_dims=None,
        lr=1e-3,
        epochs=150,
        batch_size=256,
        l1=0.0,
        l2=0.0,
        random_state=42,
        verbose=False,
    ),
    "Ridge": lambda: TorchRegressor(
        hidden_dims=None,
        lr=1e-3,
        epochs=150,
        batch_size=256,
        l1=0.0,
        l2=1.0,  # acts like Ridge(alpha=1.0)
        random_state=42,
        verbose=False,
    ),
    "Lasso": lambda: TorchRegressor(
        hidden_dims=None,
        lr=1e-3,
        epochs=150,
        batch_size=256,
        l1=0.1,  # L1-penalty, approx alpha=0.1
        l2=0.0,
        random_state=42,
        verbose=False,
    ),
    "Elastic Net": lambda: TorchRegressor(
        hidden_dims=None,
        lr=1e-3,
        epochs=150,
        batch_size=256,
        l1=0.05,  # 0.1 * 0.5
        l2=0.05,  # 0.1 * (1-0.5)
        random_state=42,
        verbose=False,
    ),
    "Neural Network": lambda: TorchRegressor(
        hidden_dims=(100, 50),
        lr=1e-3,
        epochs=200,
        batch_size=256,
        l1=0.0,
        l2=1e-4,
        random_state=42,
        verbose=False,
    ),
    # PyTorch KNN
    "KNN": lambda: TorchKNNRegressor(
        n_neighbors=5,
        batch_size=512,
    ),

    # Random Forest–like via XGBoost in RF-style mode (GPU)
    "Random Forest": lambda: XGBRegressor(
        n_estimators=200,          # number of trees
        max_depth=8,               # deeper trees for RF-like behavior
        learning_rate=1.0,         # RF-style (no shrinkage)
        subsample=0.8,             # row subsampling (bagging)
        colsample_bytree=0.8,      # feature subsampling
        reg_lambda=1.0,
        tree_method="hist",
        device="cuda",
        random_state=42,
        objective="reg:squarederror",
    ),

    # ExtraTrees-like via XGBoost with extra randomness (GPU)
    "Extra Trees": lambda: XGBRegressor(
        n_estimators=200,
        max_depth=8,
        learning_rate=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        colsample_bynode=0.5,      # more randomness per split
        tree_method="hist",
        device="cuda",
        random_state=42,
        objective="reg:squarederror",
    ),

    # XGBoost Gradient Boosting (GPU)
    "Gradient Boosting": lambda: XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=1.0,
        tree_method="hist",
        device="cuda",
        random_state=42,
        objective="reg:squarederror",
    ),
}

# =============================================================================
# Evaluation helpers
# =============================================================================

def standardize_train_test(X_train_df, X_test_df):
    mean = X_train_df.mean(axis=0)
    std = X_train_df.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train_df - mean) / std
    X_test = (X_test_df - mean) / std
    return X_train.values.astype(np.float32), X_test.values.astype(np.float32), mean, std

def evaluate_model(model_factory, X_df, y, cv_folds=5):
    kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

    mae_list = []
    rmse_list = []
    r2_list = []
    median_error_list = []

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X_df)):
        X_train_df = X_df.iloc[train_idx]
        X_test_df = X_df.iloc[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        X_train_np, X_test_np, _, _ = standardize_train_test(X_train_df, X_test_df)

        model = model_factory()
        model.fit(X_train_np, y_train)
        y_pred = model.predict(X_test_np).reshape(-1)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(((y_test - y_pred) ** 2).mean())
        r2 = r2_score(y_test, y_pred)
        med_err = median_absolute_error(y_test, y_pred)

        mae_list.append(mae)
        rmse_list.append(rmse)
        r2_list.append(r2)
        median_error_list.append(med_err)

    metrics = {
        "MAE": float(np.mean(mae_list)),
        "MAE_std": float(np.std(mae_list)),
        "RMSE": float(np.mean(rmse_list)),
        "R2": float(np.mean(r2_list)),
        "Median_Error": float(np.mean(median_error_list)),
        "Median_Error_std": float(np.std(median_error_list)),
    }
    return metrics

def permutation_importance_generic(model, X_test_np, y_test_np, n_repeats=10):
    """
    Model-agnostic permutation importance using MAE.
    Works with any model having predict().
    """
    y_test_np = np.asarray(y_test_np, dtype=np.float32)
    X_test_np = np.asarray(X_test_np, dtype=np.float32)

    y_pred = model.predict(X_test_np).reshape(-1)
    baseline = mean_absolute_error(y_test_np, y_pred)

    n_samples, n_features = X_test_np.shape
    importances = np.zeros((n_repeats, n_features), dtype=np.float32)

    for j in range(n_features):
        for r in range(n_repeats):
            X_perm = X_test_np.copy()
            perm_idx = np.random.permutation(n_samples)
            # permute this feature across cells
            X_perm[:, j] = X_perm[perm_idx, j]
            y_perm_pred = model.predict(X_perm).reshape(-1)
            err = mean_absolute_error(y_test_np, y_perm_pred)
            importances[r, j] = err - baseline

    return importances.mean(axis=0), importances.std(axis=0)

def main():

# =============================================================================
# Data loading
# =============================================================================
    parser = argparse.ArgumentParser(
        description="Predict hypoxia scores from a normalized single-cell expression matrix.",
        usage="%(prog)s path_to_normalized_single_cell_expression_matrix_tsv"
    )

    parser.add_argument(
        "datpath",
        metavar="input.tsv",
        help="Path to the normalized single-cell expression matrix in TSV format."
    )

    args = parser.parse_args()

    expDat, label = load_data(args.datpath)

    print(f"Loaded data for {len(expDat)} cells with hypoxia information")
    print(f"Hypoxia range: {label.min():.0f} - {label.max():.0f}")
    print(f"Number of genes: {expDat.shape[1]}")

    # Quick distribution plots
    nonzero = expDat.values.flatten()
    nonzero = nonzero[nonzero != 0]

    print(pd.Series(nonzero).describe())
    plt.hist(nonzero, bins=100)
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.savefig("Data_Distribution_Histogram.pdf")
    plt.close()

# =============================================================================
# Gene selection
# =============================================================================
    X = select_genes(expDat, min_exp=0.1, fold_change=3)
    y = label.values.astype(np.float32)
    print(f"Selected {X.shape[1]} genes for analysis")

# =============================================================================
# Preprocessing
# =============================================================================
    X_log = preprocess_data(X, "log")
    X_sqrt = preprocess_data(X, "sqrt")
    X_rank = preprocess_data(X, "rank")
    print("Data preprocessing complete")

# =============================================================================
# Run evaluation for all transforms and models
# =============================================================================

    results = []
    transforms = {
        "Log": X_log,
        "Original": X,
        "Sqrt": X_sqrt,
        "Rank": X_rank,
    }

    print("Evaluating all models with different data transformations on GPU...\n")

    for transform_name, X_transformed in transforms.items():
        print(f"\n=== Transformation: {transform_name} ===")
        for model_name, factory in models.items():
            print(f"  Evaluating {model_name}...", end="")
            try:
                metrics = evaluate_model(factory, X_transformed, y, cv_folds=5)
                results.append(
                    {
                        "Model": model_name,
                        "Transform": transform_name,
                        "MAE": metrics["MAE"],
                        "MAE_std": metrics["MAE_std"],
                        "RMSE": metrics["RMSE"],
                        "R2": metrics["R2"],
                        "Median_Error": metrics["Median_Error"],
                        "Median_Error_std": metrics["Median_Error_std"],
                    }
                )
                results_df = pd.DataFrame(results)
                tag = f"{_safe_tag(model_name)}_{_safe_tag(transform_name)}"
                csv_name = f"model_{tag}_results_gpu_allmodels.csv"
                results_df.to_csv(csv_name, sep="\t", index=False)
                print(f" Median Error: {metrics['Median_Error']:.2f}")
            except Exception as e:
                print(f" Failed: {e}")

    results_df = pd.DataFrame(results)
    results_df.to_csv("model_results_gpu_allmodels.tsv", sep="\t", index=False)
    print("\nEvaluation complete!")
    print(results_df)

# =============================================================================
# Show best configs & compute permutation importance on GPU-backed models
# =============================================================================

    best_models = results_df.sort_values("Median_Error").head(5)
    print("\nTop 5 Models by Median Error:")
    print("=" * 80)
    for _, row in best_models.iterrows():
        print(
            f"{row['Model']:20s} ({row['Transform']:8s}): "
            f"Median Error = {row['Median_Error']:.2f} ± {row['Median_Error_std']:.2f}, "
            f"R² = {row['R2']:.3f}"
        )

    for _, row in best_models.iterrows():
        model_name = row["Model"]
        transform_name = row["Transform"]
        median_err = row["Median_Error"]
        median_err_sd = row["Median_Error_std"]
        r2 = row["R2"]

        print(
            f"\nPermutation importance for {model_name:20s} ({transform_name:8s}): "
            f"Median Error = {median_err:.2f} ± {median_err_sd:.2f}, R² = {r2:.3f}"
        )

        X_use = transforms[transform_name]
        gene_names = list(X_use.columns)

        X_tr_df, X_te_df, y_tr, y_te = train_test_split(
            X_use, y, test_size=0.2, random_state=42
        )
        X_tr_np, X_te_np, _, _ = standardize_train_test(X_tr_df, X_te_df)

        model = models[model_name]()
        model.fit(X_tr_np, y_tr)

        perm_mean, perm_std = permutation_importance_generic(
            model, X_te_np, y_te, n_repeats=30
        )

        perm_df = pd.DataFrame(
            {
                "Gene": gene_names,
                "PermImportanceMean": perm_mean,
                "PermImportanceStd": perm_std,
            }
        ).sort_values("PermImportanceMean", ascending=False)

        tag = f"{_safe_tag(model_name)}_{_safe_tag(transform_name)}"
        perm_csv = f"TopGenes_{tag}_PermutationImportance_gpu_allmodels.csv"
        perm_df.to_csv(perm_csv, index=False)
        print(f"  [Saved] {perm_csv}")
        print("  Top 10 genes by permutation importance:")
        _print_top(perm_df, "PermImportanceMean", k=10)

    print("\nDone. All listed models are now using GPU-backed implementations (PyTorch, XGBoost).")

if __name__ =="__main__":
    main()

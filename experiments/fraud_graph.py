"""S4: Real Graph Fraud Detection Model on the Elliptic Bitcoin Transaction Graph.

Dataset: Elliptic Bitcoin Dataset (`yhoma/elliptic-bitcoin-dataset` / Weber et al., KDD 2019).
203,769 transactions, 234,355 directed edges, 49 timesteps (100% of edges lie within the
same timestep).

Strict anti-leakage protocol:
  - Train: timesteps 1..34 (early stopping split inside train: 1..28 train, 29..34 val).
  - Test:  timesteps 35..49 (never touched during training or threshold selection!).
  - Local-only baselines use ONLY the 93 local transaction features (cols 2..94), NOT
    Elliptic's pre-computed 72 neighbor-aggregated columns.
  - Graph models compute explicit unsupervised neighbor features from `edgelist` (and a
    2-layer PyTorch GraphSAGE GNN over the real directed/undirected transaction graph).
  - Unlabeled nodes participate in message passing ONLY (no label leakage).

Also connects S4 back to Blackout Drill's core thesis (`detect.py`):
  Feeds real test fraud-model scores into Page's CUSUM detector to measure detection delay
  for (a) a stuck scorer and (b) stale/dropped graph features (HTTP 200, edges silently lost).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blackoutdrill.detect import cusum, first_alarm, score_llr, threshold  # noqa: E402


def load_elliptic():
    d = ROOT / "data/elliptic"
    t0 = time.time()
    # Read features efficiently in float32 via pandas
    feat_df = pd.read_csv(d / "elliptic_txs_features.csv", header=None)
    tx_ids = feat_df.iloc[:, 0].to_numpy(dtype=np.int64)
    timesteps = feat_df.iloc[:, 1].to_numpy(dtype=np.int32)
    X_all = feat_df.iloc[:, 2:].to_numpy(dtype=np.float32)  # 165 cols: 93 local + 72 aggregated
    # Verify exact column split (Elliptic has 93 local + 72 aggregated = 165, or 94? Check metadata!)
    n_feat = X_all.shape[1]
    n_local = 93 if n_feat == 165 else 94
    X_local = X_all[:, :n_local]

    classes_df = pd.read_csv(d / "elliptic_txs_classes.csv")
    id_to_cls = dict(zip(classes_df["txId"].to_numpy(dtype=np.int64), classes_df["class"].astype(str)))
    # Label mapping: 1 = illicit (positive/fraud), 0 = licit, -1 = unknown
    y = np.array([1 if id_to_cls[tid] == "1" else (0 if id_to_cls[tid] == "2" else -1) for tid in tx_ids], dtype=np.int8)

    id_to_idx = {int(tid): i for i, tid in enumerate(tx_ids)}
    edges_df = pd.read_csv(d / "elliptic_txs_edgelist.csv")
    src = np.array([id_to_idx[int(u)] for u in edges_df["txId1"]], dtype=np.int64)
    dst = np.array([id_to_idx[int(v)] for v in edges_df["txId2"]], dtype=np.int64)

    same_ts = float((timesteps[src] == timesteps[dst]).mean())
    print(f"Loaded Elliptic in {time.time()-t0:.1f}s: N={len(tx_ids)}, E={len(src)}, n_feat={n_feat}, n_local={n_local}, same_ts={same_ts:.4f}", flush=True)
    return X_local, X_all, y, timesteps, src, dst, same_ts


def build_graph_features(X_local: np.ndarray, src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Compute strictly unsupervised graph features from edgelist + local features (zero label leakage)."""
    n = X_local.shape[0]
    ones = np.ones(len(src), dtype=np.float32)
    adj_dir = sparse.csr_matrix((ones, (src, dst)), shape=(n, n))
    adj_in = sparse.csr_matrix((ones, (dst, src)), shape=(n, n))
    adj_undir = ((adj_dir + adj_in) > 0).astype(np.float32).tocsr()

    deg_out = np.asarray(adj_dir.sum(1)).ravel()
    deg_in = np.asarray(adj_in.sum(1)).ravel()
    deg_tot = np.asarray(adj_undir.sum(1)).ravel()

    # Row-normalized aggregation operators
    inv_in = np.where(deg_in > 0, 1.0 / np.maximum(deg_in, 1.0), 0.0).astype(np.float32)
    inv_out = np.where(deg_out > 0, 1.0 / np.maximum(deg_out, 1.0), 0.0).astype(np.float32)
    inv_tot = np.where(deg_tot > 0, 1.0 / np.maximum(deg_tot, 1.0), 0.0).astype(np.float32)

    A_in = sparse.diags(inv_in) @ adj_in
    A_out = sparse.diags(inv_out) @ adj_dir
    A_undir = sparse.diags(inv_tot) @ adj_undir

    # 1-hop neighbor means (in, out) and 1-hop undirected std (via E[X^2]-E[X]^2) + 2-hop mean on top-16 PCA-free cols
    nb_in_mean = A_in @ X_local
    nb_out_mean = A_out @ X_local
    nb_mean = A_undir @ X_local
    nb_sq = A_undir @ (X_local ** 2)
    nb_std = np.sqrt(np.maximum(nb_sq - nb_mean ** 2, 0.0))

    # Neighbor difference (local - neighbor mean) catches anomalous transactions in normal neighborhoods
    nb_diff = X_local - nb_mean

    # Compact degree & component structural features
    struct = np.stack(
        [
            np.log1p(deg_in),
            np.log1p(deg_out),
            np.log1p(deg_tot),
            deg_out - deg_in,
            (deg_in > 0).astype(np.float32),
            (deg_out > 0).astype(np.float32),
        ],
        axis=1,
    )
    # 10 iterations of damped PageRank per graph (strictly within same timestep since edges never cross timesteps)
    pr = np.full(n, 1.0, dtype=np.float32)
    d_out_safe = np.where(deg_out > 0, 1.0 / np.maximum(deg_out, 1.0), 0.0).astype(np.float32)
    P_t = (sparse.diags(d_out_safe) @ adj_dir).T.tocsr()
    for _ in range(10):
        pr = 0.15 + 0.85 * (P_t @ pr)
    struct = np.concatenate([struct, np.log1p(pr)[:, None]], axis=1)

    X_graph = np.concatenate([X_local, struct, nb_in_mean, nb_out_mean, nb_std, nb_diff], axis=1).astype(np.float32)
    return X_graph, adj_undir


class GraphSAGE(nn.Module):
    """2-layer inductive GraphSAGE (concat self + mean neighbor), pure PyTorch."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.lin1_self = nn.Linear(in_dim, hidden)
        self.lin1_nb = nn.Linear(in_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.lin2_self = nn.Linear(hidden, hidden // 2)
        self.lin2_nb = nn.Linear(hidden, hidden // 2)
        self.norm2 = nn.LayerNorm(hidden // 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        nb1 = torch.sparse.mm(adj_norm, x)
        h1 = self.norm1(self.lin1_self(x) + self.lin1_nb(nb1)).relu()
        h1 = self.drop(h1)
        nb2 = torch.sparse.mm(adj_norm, h1)
        h2 = self.norm2(self.lin2_self(h1) + self.lin2_nb(nb2)).relu()
        h2 = self.drop(h2)
        return self.head(h2).squeeze(-1)


def to_torch_norm_adj(adj_undir: sparse.csr_matrix) -> torch.Tensor:
    deg = np.asarray(adj_undir.sum(1)).ravel()
    inv = np.where(deg > 0, 1.0 / deg, 0.0).astype(np.float32)
    an = (sparse.diags(inv) @ adj_undir).tocoo()
    idx = torch.tensor(np.vstack([an.row, an.col]), dtype=torch.long)
    val = torch.tensor(an.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, size=an.shape).coalesce()


def best_threshold_on_val(y_true, probs):
    p, r, t = precision_recall_curve(y_true, probs)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    k = int(np.argmax(f1))
    return float(t[k]), float(f1[k])


def metrics(y_true, probs, thr: float):
    pred = (probs >= thr).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1_illicit_val_thr": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "f1_illicit_05": round(float(f1_score(y_true, (probs >= 0.5).astype(int), zero_division=0)), 4),
        "threshold": round(float(thr), 4),
    }


def main():
    t0 = time.time()
    X_local, X_all, y, timesteps, src, dst, same_ts = load_elliptic()
    X_graph, adj_undir = build_graph_features(X_local, src, dst)

    tr_full = (timesteps <= 34) & (y >= 0)
    tr_sub = (timesteps <= 28) & (y >= 0)
    val_sub = (timesteps >= 29) & (timesteps <= 34) & (y >= 0)
    te_mask = (timesteps >= 35) & (y >= 0)
    te_pre = (timesteps >= 35) & (timesteps <= 42) & (y >= 0)
    te_post = (timesteps >= 43) & (y >= 0)

    y_tr_sub, y_val, y_tr_full, y_te = y[tr_sub], y[val_sub], y[tr_full], y[te_mask]
    pos_weight = float((y_tr_full == 0).sum() / max((y_tr_full == 1).sum(), 1))

    results = {
        "dataset": {
            "name": "Elliptic Bitcoin Transaction Graph (Weber et al., KDD 2019)",
            "source": "yhoma/elliptic-bitcoin-dataset",
            "nodes": int(len(y)),
            "edges": int(len(src)),
            "edges_within_same_timestep": round(same_ts, 4),
            "n_local_features": int(X_local.shape[1]),
            "n_total_features": int(X_all.shape[1]),
            "n_graph_features_engineered": int(X_graph.shape[1]),
            "train_labeled": int(tr_full.sum()),
            "train_illicit": int((y_tr_full == 1).sum()),
            "test_labeled": int(te_mask.sum()),
            "test_illicit": int((y_te == 1).sum()),
            "split": "train=1..34 (val=29..34 for threshold/early-stop), test=35..49",
        },
        "models": {},
    }
    te_probs = {}

    # 1. Logistic Regression (local features only, NO graph)
    scaler = StandardScaler().fit(X_local[tr_full])
    lr = LogisticRegression(class_weight="balanced", max_iter=300, C=0.5)
    lr.fit(scaler.transform(X_local[tr_sub]), y_tr_sub)
    thr_lr, _ = best_threshold_on_val(y_val, lr.predict_proba(scaler.transform(X_local[val_sub]))[:, 1])
    lr.fit(scaler.transform(X_local[tr_full]), y_tr_full)
    p_lr_te = lr.predict_proba(scaler.transform(X_local[te_mask]))[:, 1]
    te_probs["logreg_local"] = p_lr_te
    results["models"]["logreg_local"] = {
        **metrics(y_te, p_lr_te, thr_lr),
        "pr_auc_ts_35_42": round(float(average_precision_score(y[te_pre], lr.predict_proba(scaler.transform(X_local[te_pre]))[:, 1])), 4),
        "pr_auc_ts_43_49": round(float(average_precision_score(y[te_post], lr.predict_proba(scaler.transform(X_local[te_post]))[:, 1])), 4),
    }
    print("logreg_local:", results["models"]["logreg_local"], flush=True)

    # 2. LightGBM (local features only, NO graph)
    def run_lgbm(name, X):
        m_val = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8,
            scale_pos_weight=pos_weight, random_state=0, n_jobs=8, verbose=-1,
        )
        m_val.fit(X[tr_sub], y_tr_sub)
        thr, _ = best_threshold_on_val(y_val, m_val.predict_proba(X[val_sub])[:, 1])
        m = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8,
            scale_pos_weight=pos_weight, random_state=0, n_jobs=8, verbose=-1,
        )
        m.fit(X[tr_full], y_tr_full)
        p_te = m.predict_proba(X[te_mask])[:, 1]
        p_pre = m.predict_proba(X[te_pre])[:, 1]
        p_post = m.predict_proba(X[te_post])[:, 1]
        te_probs[name] = p_te
        results["models"][name] = {
            **metrics(y_te, p_te, thr),
            "pr_auc_ts_35_42": round(float(average_precision_score(y[te_pre], p_pre)), 4),
            "pr_auc_ts_43_49": round(float(average_precision_score(y[te_post], p_post)), 4),
        }
        print(f"{name}:", results["models"][name], flush=True)
        return m

    run_lgbm("lgbm_local", X_local)
    m_graph = run_lgbm("lgbm_graph", X_graph)
    run_lgbm("lgbm_elliptic_all_165", X_all)

    # 3. 2-layer PyTorch GraphSAGE over the real transaction graph
    torch.manual_seed(0)
    sc_g = StandardScaler().fit(X_local[timesteps <= 34])
    Xt = torch.tensor(np.clip(sc_g.transform(X_local), -10.0, 10.0), dtype=torch.float32)
    adj_t = to_torch_norm_adj(adj_undir)
    yt = torch.tensor(np.maximum(y, 0), dtype=torch.float32)
    idx_tr_sub = torch.tensor(np.flatnonzero(tr_sub), dtype=torch.long)
    idx_val = torch.tensor(np.flatnonzero(val_sub), dtype=torch.long)
    idx_tr_full = torch.tensor(np.flatnonzero(tr_full), dtype=torch.long)
    pw = torch.tensor([min(pos_weight, 10.0)], dtype=torch.float32)

    def train_sage(train_idx, epochs=120):
        torch.manual_seed(0)
        net = GraphSAGE(Xt.shape[1], hidden=128, dropout=0.25)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        best_ap, best_ep, best_state = -1.0, epochs, None
        for ep in range(1, epochs + 1):
            net.train()
            logits = net(Xt, adj_t)
            loss = crit(logits[train_idx], yt[train_idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if train_idx is idx_tr_sub and ep % 10 == 0:
                net.eval()
                with torch.no_grad():
                    pv = torch.sigmoid(net(Xt, adj_t)[idx_val]).numpy()
                ap = average_precision_score(y_val, pv)
                if ap > best_ap:
                    best_ap, best_ep = ap, ep
                    best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net, best_ep

    sage_val, best_ep = train_sage(idx_tr_sub, epochs=120)
    with torch.no_grad():
        pv = torch.sigmoid(sage_val(Xt, adj_t)[idx_val]).numpy()
    thr_sage, _ = best_threshold_on_val(y_val, pv)
    sage, _ = train_sage(idx_tr_full, epochs=best_ep)
    with torch.no_grad():
        p_all = torch.sigmoid(sage(Xt, adj_t)).numpy()
    p_sage_te = p_all[te_mask]
    te_probs["graphsage"] = p_sage_te
    results["models"]["graphsage"] = {
        **metrics(y_te, p_sage_te, thr_sage),
        "best_epoch": int(best_ep),
        "pr_auc_ts_35_42": round(float(average_precision_score(y[te_pre], p_all[te_pre])), 4),
        "pr_auc_ts_43_49": round(float(average_precision_score(y[te_post], p_all[te_post])), 4),
    }
    print("graphsage:", results["models"]["graphsage"], flush=True)

    # 4. Silent graph-pipeline failure -> CUSUM detection using real model scores!
    # When the graph feature pipeline silently breaks (all edges dropped / zeroed),
    # lgbm_graph still returns HTTP 200 probabilities — simulate that exact failure mode.
    n_struct_plus_nb = X_graph.shape[1] - X_local.shape[1]
    X_graph_broken = X_graph[te_mask].copy()
    X_graph_broken[:, X_local.shape[1]:] = 0.0  # all graph neighbor & degree features silently zeroed
    p_stale_graph = m_graph.predict_proba(X_graph_broken)[:, 1]
    p_healthy = te_probs["lgbm_graph"]
    p_stuck = np.clip(np.random.default_rng(0).normal(0.02, 0.003, len(p_healthy)), 0.0, 1.0)

    # Also report how badly accuracy degrades silently when edges drop!
    results["stale_graph_silent_degradation"] = {
        "healthy_pr_auc": round(float(average_precision_score(y_te, p_healthy)), 4),
        "edges_dropped_pr_auc": round(float(average_precision_score(y_te, p_stale_graph)), 4),
        "healthy_mean_score": round(float(p_healthy.mean()), 4),
        "edges_dropped_mean_score": round(float(p_stale_graph.mean()), 4),
    }

    h = threshold(100_000)
    rng = np.random.default_rng(0)
    cusum_res = {}
    sample_streams = 200
    for fault_name, broken_pool in (
        ("stuck_at_low_score", p_stuck),
        ("edges_dropped_stale_graph", p_stale_graph),
    ):
        # Fit LLR on first half of healthy vs broken scores, evaluate on held-out streams
        mid = len(p_healthy) // 2
        llr_fn = score_llr(p_healthy[:mid], broken_pool[:mid])
        broken_streams = rng.choice(broken_pool[mid:], size=(sample_streams, 2000), replace=True)
        quiet_streams = rng.choice(p_healthy[mid:], size=(sample_streams, 5000), replace=True)
        delays = first_alarm(llr_fn(broken_streams), h)
        quiet = first_alarm(llr_fn(quiet_streams), h)
        cusum_res[fault_name] = {
            "mean_payments_to_alarm": round(float(delays[delays > 0].mean()), 1) if (delays > 0).any() else -1,
            "missed": int((delays < 0).sum()),
            "false_alarms_per_100k": round(float((quiet > 0).sum() / (sample_streams * 5000) * 1e5), 3),
        }
    results["cusum_on_real_scores"] = cusum_res
    print("cusum_on_real_scores:", cusum_res, flush=True)

    # Per-timestep F1 (using val threshold) for temporal plot
    ts_te = timesteps[te_mask]
    uniq_ts = sorted(np.unique(ts_te).tolist())
    per_ts = {}
    for name, probs in te_probs.items():
        thr = results["models"][name]["threshold"]
        per_ts[name] = [round(float(f1_score(y_te[ts_te == t], (probs[ts_te == t] >= thr).astype(int), zero_division=0)), 4) for t in uniq_ts]
    results["by_timestep"] = {"timesteps": uniq_ts, "f1_illicit": per_ts}
    results["seconds"] = round(time.time() - t0, 1)

    out_json = ROOT / "results/fraud_graph.json"
    out_json.write_text(json.dumps(results, indent=1))

    # Plot 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for name in ("logreg_local", "lgbm_local", "lgbm_graph", "graphsage"):
        axes[0].plot(uniq_ts, per_ts[name], marker="o", linewidth=1.8, markersize=4, label=name)
    axes[0].axvline(43, color="#555555", linestyle="--", linewidth=1.2, label="ts=43 shutdown")
    axes[0].set_title("Illicit F1 by test timestep")
    axes[0].set_xlabel("Timestep (test 35–49)")
    axes[0].set_ylabel("F1 score (illicit class)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    for name in ("logreg_local", "lgbm_local", "lgbm_graph", "graphsage"):
        prec, rec, _ = precision_recall_curve(y_te, te_probs[name])
        ap = results["models"][name]["pr_auc"]
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{name} (AP={ap:.3f})")
    axes[1].set_title("Precision–Recall (timesteps 35–49)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5)

    # Panel C: CUSUM trace on a single stream of healthy -> broken (edges dropped!)
    mid = len(p_healthy) // 2
    llr_stale = score_llr(p_healthy[:mid], p_stale_graph[:mid])
    stream = np.concatenate([p_healthy[mid : mid + 100], p_stale_graph[mid : mid + 250]])
    c_trace = cusum(llr_stale(stream))
    axes[2].plot(c_trace, color="#d62728", linewidth=1.8, label="CUSUM S_n")
    axes[2].axvline(100, color="#333333", linestyle="--", linewidth=1.2, label="edges dropped at t=100")
    axes[2].axhline(h, color="#1f77b4", linestyle=":", linewidth=1.5, label=f"alarm h={h:.1f}")
    axes[2].set_title("CUSUM catches dropped graph pipeline")
    axes[2].set_xlabel("Transactions")
    axes[2].set_ylabel("CUSUM statistic")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=7.5)

    fig.suptitle("S4 Real Graph Fraud Model (Elliptic Bitcoin, temporal split)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ROOT / "results/fraud_graph.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_json} in {results['seconds']}s")


if __name__ == "__main__":
    main()

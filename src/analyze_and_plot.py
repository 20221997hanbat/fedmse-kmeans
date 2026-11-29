import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless figure export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from Model.KMeansCentroid import KMeansOneClassClassifier

plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3


def safe_paired_tests(base_vals, target_vals):
  diff = target_vals - base_vals
  if len(diff) < 2 or np.allclose(diff, 0.0):
    return np.nan, np.nan
  _, t_p = stats.ttest_rel(target_vals, base_vals)
  try:
    _, w_p = stats.wilcoxon(diff)
  except ValueError:
    w_p = np.nan
  return float(t_p), float(w_p)


def get_converged_best_df(df):
  """Select best round >= 5 per run (fallback to final round if stopped < 5)."""
  selected_frames = []
  for _, run_df in df.groupby("run"):
    post5 = run_df[run_df["round"] >= 5]
    if len(post5) > 0:
      k1_round_means = post5[post5["k"] == 1].groupby("round")["roc_auc"].mean()
      best_round = int(k1_round_means.idxmax())
    else:
      best_round = int(run_df["round"].max())
    selected_frames.append(run_df[run_df["round"] == best_round])
  return pd.concat(selected_frames, ignore_index=True)


def summarize_by_k(final_df, conv_df):
  k_list = sorted(final_df["k"].unique())
  base_final_runs = final_df[final_df["k"] == 1].groupby("run")["roc_auc"].mean()
  base_final_pairs = final_df[final_df["k"] == 1].set_index(["run", "client"])["roc_auc"]

  rows = []
  for k in k_list:
    sub_f = final_df[final_df["k"] == k]
    sub_c = conv_df[conv_df["k"] == k]

    run_auc_f = sub_f.groupby("run")["roc_auc"].mean()
    run_auc_c = sub_c.groupby("run")["roc_auc"].mean()
    run_pr = sub_f.groupby("run")["pr_auc"].mean()
    run_fpr95 = sub_f.groupby("run")["fpr_at_tpr95"].mean()
    run_worst = sub_f.groupby("run")["roc_auc"].min()
    run_client_std = sub_f.groupby("run")["roc_auc"].std()

    # Paired tests across (run, client) and across run means
    cur_pairs = sub_f.set_index(["run", "client"])["roc_auc"].reindex(base_final_pairs.index)
    t_pair, w_pair = safe_paired_tests(base_final_pairs.values, cur_pairs.values)
    t_run, w_run = safe_paired_tests(
      base_final_runs.values, run_auc_f.reindex(base_final_runs.index).values
    )

    rows.append({
      "k": k,
      "final_auc_mean": run_auc_f.mean(),
      "final_auc_std": run_auc_f.std(ddof=1),
      "delta_final_auc_pp": (run_auc_f.mean() - base_final_runs.mean()) * 100.0,
      "conv_best_auc_mean": run_auc_c.mean(),
      "conv_best_auc_std": run_auc_c.std(ddof=1),
      "worst_client_auc_mean": run_worst.mean(),
      "client_gap_std_mean": run_client_std.mean(),
      "pr_auc_mean": run_pr.mean(),
      "fpr_at_tpr95_mean": run_fpr95.mean(),
      "wcss_mean": sub_f["wcss"].mean(),
      "silhouette_mean": sub_f["silhouette"].mean(),
      "encode_ms_mean": sub_f["encode_time_ms"].mean(),
      "fit_ms_mean": sub_f["fit_time_ms"].mean(),
      "score_ms_mean": sub_f["score_time_ms"].mean(),
      "paired_ttest_p_client": t_pair,
      "wilcoxon_p_client": w_pair,
      "paired_ttest_p_run": t_run,
      "wilcoxon_p_run": w_run,
    })

  return pd.DataFrame(rows)


def summarize_by_client(final_df, target_k):
  pivot_mean = final_df.pivot_table(
    index="client", columns="k", values="roc_auc", aggfunc="mean", dropna=False
  )
  pivot_std = final_df.pivot_table(
    index="client", columns="k", values="roc_auc", aggfunc="std", dropna=False
  )  # Keep all-NaN columns when num_runs == 1

  out = pd.DataFrame(index=pivot_mean.index)
  for k in pivot_mean.columns:
    out[f"k{k}_mean"] = pivot_mean[k]
    out[f"k{k}_std"] = pivot_std[k] if k in pivot_std.columns else np.nan
  if 1 in pivot_mean.columns and target_k in pivot_mean.columns:
    out[f"delta_k{target_k}_vs_k1_pp"] = (pivot_mean[target_k] - pivot_mean[1]) * 100.0
  return out.reset_index()


def plot_k_sensitivity(summary_k, final_df, fig_dir):
  # Identify bottom-3 vulnerable clients under K=1
  k1_client_means = final_df[final_df["k"] == 1].groupby("client")["roc_auc"].mean()
  vuln_clients = k1_client_means.nsmallest(min(3, len(k1_client_means))).index.tolist()
  vuln_means = (
    final_df[final_df["client"].isin(vuln_clients)]
    .groupby("k")["roc_auc"]
    .mean()
    .reindex(summary_k["k"])
  )

  fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
  ks = summary_k["k"].values

  # Left: Overall vs Vulnerable-3 AUC
  axes[0].plot(ks, summary_k["final_auc_mean"], marker="o", linewidth=2, label="All Clients Mean AUC")
  axes[0].plot(ks, vuln_means.values, marker="s", linestyle="--", linewidth=2,
               label=f"Bottom-{len(vuln_clients)} Vulnerable Mean AUC")
  axes[0].set_title("(a) Detection Performance vs. Number of Centroids (K)")
  axes[0].set_xlabel("Number of Centroids (K)")
  axes[0].set_ylabel("ROC-AUC")
  axes[0].set_xticks(ks)
  axes[0].legend()

  # Right: Unsupervised WCSS (Elbow) & Silhouette
  ax_wcss = axes[1]
  ax_sil = ax_wcss.twinx()
  l1 = ax_wcss.plot(ks, summary_k["wcss_mean"], marker="o", color="tab:blue",
                    linewidth=2, label="WCSS (Elbow, Left)")
  valid_sil = summary_k.dropna(subset=["silhouette_mean"])
  l2 = ax_sil.plot(valid_sil["k"], valid_sil["silhouette_mean"], marker="^",
                   color="tab:orange", linestyle="--", linewidth=2,
                   label="Silhouette Score (Right)")
  ax_wcss.set_title("(b) Unsupervised Cluster Quality on Normal Latents")
  ax_wcss.set_xlabel("Number of Centroids (K)")
  ax_wcss.set_ylabel("WCSS (Inertia)", color="tab:blue")
  ax_sil.set_ylabel("Silhouette Score", color="tab:orange")
  ax_wcss.set_xticks(ks)

  lines = l1 + l2
  labels = [ln.get_label() for ln in lines]
  ax_wcss.legend(lines, labels, loc="best")

  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, "fig1_k_sensitivity_and_elbow.png"))
  plt.close()


def plot_client_comparison(client_df, target_k, fig_dir):
  sorted_df = client_df.sort_values("k1_mean").reset_index(drop=True)
  x = np.arange(len(sorted_df))
  width = 0.38

  k1_std = sorted_df["k1_std"].fillna(0)
  kt_std = sorted_df[f"k{target_k}_std"].fillna(0)

  fig, ax = plt.subplots(figsize=(max(9, len(sorted_df) * 0.6), 4.8))
  ax.bar(x - width / 2, sorted_df["k1_mean"], width,
         yerr=k1_std, capsize=3,
         label="Baseline (K=1)", color="#7f8c8d")
  ax.bar(x + width / 2, sorted_df[f"k{target_k}_mean"], width,
         yerr=kt_std, capsize=3,
         label=f"Proposed K-Means (K={target_k})", color="#2980b9")

  short_names = [c.replace("NBa-Scen2-", "") for c in sorted_df["client"]]
  ax.set_xticks(x)
  ax.set_xticklabels(short_names, rotation=45, ha="right")
  ax.set_ylabel("Final ROC-AUC")
  ax.set_title(f"Per-Client AUC Comparison: Baseline (K=1) vs. K-Means (K={target_k})")

  # Include error-bar lower bounds so bars and caps never clip at the X-axis
  low_k1 = float((sorted_df["k1_mean"] - k1_std).min())
  low_kt = float((sorted_df[f"k{target_k}_mean"] - kt_std).min())
  y_min = max(0.0, min(low_k1, low_kt) - 0.02)
  ax.set_ylim(y_min, 1.045)
  ax.legend(loc="upper center", ncol=2)

  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, f"fig2_client_comparison_k{target_k}.png"))
  plt.close()


def plot_latent_pca(result_dir, client_df, target_k, fig_dir):
  latent_dir = os.path.join(result_dir, "latents")
  npz_files = glob.glob(os.path.join(latent_dir, "run0_*.npz"))
  if not npz_files:
    return

  # Compare highest-AUC client vs lowest-AUC client under K=1
  ordered = client_df.sort_values("k1_mean").reset_index(drop=True)
  vuln_row = ordered.iloc[0]
  best_row = ordered.iloc[-1]
  pair = [
    (best_row, "High-Performing Client"),
    (vuln_row, "Vulnerable Client"),
  ]

  fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.0))
  rng = np.random.default_rng(42)

  def subsample(arr, limit):
    if len(arr) <= limit:
      return arr
    idx = rng.choice(len(arr), limit, replace=False)
    return arr[idx]

  for col_idx, (row_info, tag) in enumerate(pair):
    cname = row_info["client"]
    fpath = os.path.join(latent_dir, f"run0_{cname}.npz")
    if not os.path.exists(fpath):
      continue
    data = np.load(fpath)
    tr = data["train_latent"]
    te = data["test_latent"]
    lbl = data["test_label"]

    clf = KMeansOneClassClassifier(n_clusters=target_k, random_state=42).fit(tr)
    tr_s = clf.scaler.transform(tr)
    te_s = clf.scaler.transform(te)

    pca = PCA(n_components=2, random_state=42)
    tr_2d = pca.fit_transform(tr_s)
    te_2d = pca.transform(te_s)
    k1_2d = pca.transform(np.zeros((1, tr_s.shape[1])))
    km_2d = pca.transform(clf.centroids)
    var_ratio = pca.explained_variance_ratio_ * 100.0

    norm_2d = te_2d[lbl == 0]
    abn_2d = te_2d[lbl == 1]

    tr_p = subsample(tr_2d, 1000)
    norm_p = subsample(norm_2d, 600)
    abn_p = subsample(abn_2d, 1000)

    short_c = cname.replace("NBa-Scen2-", "")
    k1_auc = row_info.get("k1_mean", np.nan)
    kt_auc = row_info.get(f"k{target_k}_mean", np.nan)
    auc_note = f"(K=1: {k1_auc:.4f}, K={target_k}: {kt_auc:.4f})"

    # Top row: Full latent space overview
    ax_full = axes[0, col_idx]
    ax_full.scatter(abn_p[:, 0], abn_p[:, 1], s=8, alpha=0.25, color="#e74c3c", label="Attack (Test)")
    ax_full.scatter(tr_p[:, 0], tr_p[:, 1], s=10, alpha=0.45, color="#3498db", label="Normal (Train)")
    ax_full.scatter(norm_p[:, 0], norm_p[:, 1], s=10, alpha=0.45, color="#2ecc71", label="Normal (Test)")
    ax_full.scatter(k1_2d[:, 0], k1_2d[:, 1], s=150, marker="X", color="black",
                    edgecolors="white", linewidths=1.2, zorder=5, label="K=1 Centroid")
    ax_full.scatter(km_2d[:, 0], km_2d[:, 1], s=170, marker="*", color="#f1c40f",
                    edgecolors="black", linewidths=0.8, zorder=6, label=f"K={target_k} Centroids")
    ax_full.set_title(f"[Full View] {tag}: {short_c}\n{auc_note}")
    ax_full.set_xlabel(f"PC1 ({var_ratio[0]:.1f}%)")
    ax_full.set_ylabel(f"PC2 ({var_ratio[1]:.1f}%)")
    ax_full.legend(fontsize=8, loc="best")

    # Bottom row: Auto zoom-in on normal clusters and centroids
    ax_zoom = axes[1, col_idx]
    norm_all = np.vstack([tr_2d, norm_2d]) if len(norm_2d) > 0 else tr_2d
    x_lo, x_hi = np.percentile(norm_all[:, 0], [1, 99])
    y_lo, y_hi = np.percentile(norm_all[:, 1], [1, 99])

    # Ensure all centroids stay strictly inside zoomed bounds
    x_lo = min(float(x_lo), float(k1_2d[:, 0].min()), float(km_2d[:, 0].min()))
    x_hi = max(float(x_hi), float(k1_2d[:, 0].max()), float(km_2d[:, 0].max()))
    y_lo = min(float(y_lo), float(k1_2d[:, 1].min()), float(km_2d[:, 1].min()))
    y_hi = max(float(y_hi), float(k1_2d[:, 1].max()), float(km_2d[:, 1].max()))

    x_pad = max((x_hi - x_lo) * 0.22, 0.5)
    y_pad = max((y_hi - y_lo) * 0.22, 0.5)
    xlim = (x_lo - x_pad, x_hi + x_pad)
    ylim = (y_lo - y_pad, y_hi + y_pad)

    # Keep nearby attack samples inside zoom window to inspect boundary separation
    in_box = (
      (abn_2d[:, 0] >= xlim[0]) & (abn_2d[:, 0] <= xlim[1]) &
      (abn_2d[:, 1] >= ylim[0]) & (abn_2d[:, 1] <= ylim[1])
    )
    abn_zoom = subsample(abn_2d[in_box], 1000)

    if len(abn_zoom) > 0:
      ax_zoom.scatter(abn_zoom[:, 0], abn_zoom[:, 1], s=12, alpha=0.35, color="#e74c3c", label="Attack (In-View)")
    ax_zoom.scatter(tr_p[:, 0], tr_p[:, 1], s=14, alpha=0.5, color="#3498db", label="Normal (Train)")
    ax_zoom.scatter(norm_p[:, 0], norm_p[:, 1], s=14, alpha=0.5, color="#2ecc71", label="Normal (Test)")
    ax_zoom.scatter(k1_2d[:, 0], k1_2d[:, 1], s=180, marker="X", color="black",
                    edgecolors="white", linewidths=1.3, zorder=5, label="K=1 Centroid")
    ax_zoom.scatter(km_2d[:, 0], km_2d[:, 1], s=210, marker="*", color="#f1c40f",
                    edgecolors="black", linewidths=0.9, zorder=6, label=f"K={target_k} Centroids")
    ax_zoom.set_xlim(xlim)
    ax_zoom.set_ylim(ylim)
    ax_zoom.set_title(f"[Zoomed Normal Region] {short_c}")
    ax_zoom.set_xlabel(f"PC1 ({var_ratio[0]:.1f}%)")
    ax_zoom.set_ylabel(f"PC2 ({var_ratio[1]:.1f}%)")
    ax_zoom.legend(fontsize=8, loc="best")

  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, f"fig3_latent_pca_k{target_k}.png"))
  plt.close()


def plot_latency(summary_k, fig_dir):
  ks = summary_k["k"].values
  x = np.arange(len(ks))  # Evenly spaced categorical positions
  width = 0.36
  enc_ms = summary_k["encode_ms_mean"].values
  score_ms = summary_k["score_ms_mean"].values

  fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

  # Left: Total breakdown (SAE Encoding vs Centroid Scoring)
  b1 = axes[0].bar(x - width / 2, enc_ms, width=width, color="#2980b9", label="SAE Encoding (ms)")
  b2 = axes[0].bar(x + width / 2, score_ms, width=width, color="#e67e22", label="Centroid Scoring (ms)")
  for bar in b1:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.1f}",
                 ha="center", va="bottom", fontsize=7.5)
  for bar in b2:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=7.5)
  axes[0].set_xticks(x)
  axes[0].set_xticklabels([str(k) for k in ks])
  axes[0].set_ylim(0, max(enc_ms.max(), score_ms.max()) * 1.30)  # Extra headroom for 2-col legend
  axes[0].set_xlabel("Number of Centroids (K)")
  axes[0].set_ylabel("Mean Inference Time per Client (ms)")
  axes[0].set_title("(a) Total Inference Latency Breakdown")
  axes[0].legend(loc="upper center", ncol=2)

  # Right: Zoomed Centroid Scoring Time across K
  b3 = axes[1].bar(x, score_ms, width=0.5, color="#e67e22", label="Centroid Scoring (ms)")
  for bar in b3:
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f} ms",
                 ha="center", va="bottom", fontsize=8)
  axes[1].set_xticks(x)
  axes[1].set_xticklabels([str(k) for k in ks])
  axes[1].set_ylim(0, max(score_ms.max() * 1.26, 0.1))  # Prevent text-legend collision
  axes[1].set_xlabel("Number of Centroids (K)")
  axes[1].set_ylabel("Centroid Scoring Time (ms)")
  axes[1].set_title("(b) Centroid Distance Scoring Overhead")
  axes[1].legend(loc="upper left")

  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, "fig4_latency_overhead.png"))
  plt.close()


def main():
  parser = argparse.ArgumentParser(description="Analyze & Plot FedMSE K-Means Results")
  parser.add_argument("--result_dir", type=str, required=True,
                      help="Directory containing client_k_metrics.csv")
  parser.add_argument("--target_k", type=int, default=3,
                      help="Highlighted K for client comparison and PCA plot")
  args = parser.parse_args()

  csv_path = os.path.join(args.result_dir, "client_k_metrics.csv")
  df = pd.read_csv(csv_path)
  final_df = df[df["is_final_round"] == True].copy()
  conv_df = get_converged_best_df(df)

  fig_dir = os.path.join(args.result_dir, "figures")
  os.makedirs(fig_dir, exist_ok=True)

  summary_k = summarize_by_k(final_df, conv_df)
  summary_client = summarize_by_client(final_df, args.target_k)

  summary_k.to_csv(os.path.join(args.result_dir, "summary_by_k.csv"), index=False)
  summary_client.to_csv(os.path.join(args.result_dir, "summary_by_client.csv"), index=False)

  plot_k_sensitivity(summary_k, final_df, fig_dir)
  plot_client_comparison(summary_client, args.target_k, fig_dir)
  plot_latent_pca(args.result_dir, summary_client, args.target_k, fig_dir)
  plot_latency(summary_k, fig_dir)

  print("\n=== Summary by K ===")
  cols = ["k", "final_auc_mean", "final_auc_std", "delta_final_auc_pp",
          "worst_client_auc_mean", "fpr_at_tpr95_mean", "wcss_mean",
          "silhouette_mean", "paired_ttest_p_client", "score_ms_mean"]
  print(summary_k[cols].to_string(index=False))
  print(f"\nSaved summaries and figures to: {args.result_dir}")


if __name__ == "__main__":
  main()
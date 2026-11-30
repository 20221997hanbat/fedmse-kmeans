import argparse
import glob
import os
import re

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


def format_client_name(name):
  """Normalize client names (fixes dataset typo like NBa-Scen22-Client-22)."""
  match = re.search(r"Client-\d+", str(name))
  if match:
    return match.group(0)
  return re.sub(r"^NBa-Scen\d+-", "", str(name))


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


def _draw_fig1_a(ax, summary_k, vuln_means, n_vuln, title):
  ks = summary_k["k"].values
  ax.plot(ks, summary_k["final_auc_mean"], marker="o", linewidth=2,
          label="All Clients Mean AUC")
  ax.plot(ks, vuln_means.values, marker="s", linestyle="--", linewidth=2,
          label=f"Bottom-{n_vuln} Vulnerable Mean AUC")
  ax.set_title(title)
  ax.set_xlabel("Number of Centroids (K)")
  ax.set_ylabel("ROC-AUC")
  ax.set_xticks(ks)
  ax.legend(loc="best")


def _draw_fig1_b(ax_wcss, summary_k, title):
  ks = summary_k["k"].values
  ax_sil = ax_wcss.twinx()
  l1 = ax_wcss.plot(ks, summary_k["wcss_mean"], marker="o", color="tab:blue",
                    linewidth=2, label="WCSS (Elbow, Left)")
  valid_sil = summary_k.dropna(subset=["silhouette_mean"])
  l2 = ax_sil.plot(valid_sil["k"], valid_sil["silhouette_mean"], marker="^",
                   color="tab:orange", linestyle="--", linewidth=2,
                   label="Silhouette Score (Right)")
  ax_wcss.set_title(title)
  ax_wcss.set_xlabel("Number of Centroids (K)")
  ax_wcss.set_ylabel("WCSS (Inertia)", color="tab:blue")
  ax_sil.set_ylabel("Silhouette Score", color="tab:orange")
  ax_wcss.set_xticks(ks)

  lines = l1 + l2
  labels = [ln.get_label() for ln in lines]
  ax_wcss.legend(lines, labels, loc="best")


def plot_k_sensitivity(summary_k, final_df, fig_dir, combined_dir):
  k1_client_means = final_df[final_df["k"] == 1].groupby("client")["roc_auc"].mean()
  vuln_clients = k1_client_means.nsmallest(min(3, len(k1_client_means))).index.tolist()
  vuln_means = (
    final_df[final_df["client"].isin(vuln_clients)]
    .groupby("k")["roc_auc"]
    .mean()
    .reindex(summary_k["k"])
  )

  # Individual: (a) AUC sensitivity
  fig, ax = plt.subplots(figsize=(6.2, 4.4))
  _draw_fig1_a(ax, summary_k, vuln_means, len(vuln_clients),
               "Detection Performance vs. Number of Centroids (K)")
  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, "fig1_a_auc_sensitivity.png"))
  plt.close()

  # Individual: (b) WCSS & Silhouette
  fig, ax = plt.subplots(figsize=(6.4, 4.4))
  _draw_fig1_b(ax, summary_k, "Unsupervised Cluster Quality on Normal Latents")
  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, "fig1_b_cluster_quality.png"))
  plt.close()

  # Combined overview
  fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
  _draw_fig1_a(axes[0], summary_k, vuln_means, len(vuln_clients),
               "(a) Detection Performance vs. Number of Centroids (K)")
  _draw_fig1_b(axes[1], summary_k,
               "(b) Unsupervised Cluster Quality on Normal Latents")
  plt.tight_layout(w_pad=2.8)
  plt.savefig(os.path.join(combined_dir, "fig1_k_sensitivity_and_elbow.png"))
  plt.close()


def _draw_client_bar_panel(ax, sub_df, target_k, title, y_lim):
  x = np.arange(len(sub_df))
  width = 0.38
  k1_std = sub_df["k1_std"].fillna(0)
  kt_std = sub_df[f"k{target_k}_std"].fillna(0)

  ax.bar(x - width / 2, sub_df["k1_mean"], width, yerr=k1_std, capsize=2.5,
         label="Baseline (K=1)", color="#7f8c8d")
  ax.bar(x + width / 2, sub_df[f"k{target_k}_mean"], width, yerr=kt_std, capsize=2.5,
         label=f"Proposed K-Means (K={target_k})", color="#2980b9")

  short_names = [format_client_name(c) for c in sub_df["client"]]
  ax.set_xticks(x)
  ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8.5)
  ax.set_ylabel("Final ROC-AUC")
  ax.set_title(title)
  ax.set_ylim(y_lim)
  ax.legend(loc="upper center", ncol=2, frameon=True)


def plot_client_comparison(client_df, target_k, fig_dir, combined_dir):
  sorted_df = client_df.sort_values("k1_mean").reset_index(drop=True)
  k1_std_all = sorted_df["k1_std"].fillna(0)
  kt_std_all = sorted_df[f"k{target_k}_std"].fillna(0)

  # Compute shared Y limits with headroom above tallest error bar for legend
  low_min = min(
    float((sorted_df["k1_mean"] - k1_std_all).min()),
    float((sorted_df[f"k{target_k}_mean"] - kt_std_all).min()),
  )
  high_max = max(
    1.0,
    float((sorted_df["k1_mean"] + k1_std_all).max()),
    float((sorted_df[f"k{target_k}_mean"] + kt_std_all).max()),
  )
  y_min = max(0.0, low_min - 0.02)
  y_span = max(high_max - y_min, 0.05)
  y_max = high_max + max(0.035, y_span * 0.18)
  y_lim = (y_min, y_max)

  if len(sorted_df) <= 25:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    _draw_client_bar_panel(
      ax, sorted_df, target_k,
      f"Per-Client AUC Comparison: Baseline (K=1) vs. K-Means (K={target_k})",
      y_lim,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"fig2_client_comparison_k{target_k}.png"))
    plt.savefig(os.path.join(combined_dir, f"fig2_client_comparison_k{target_k}.png"))
    plt.close()
    return

  # Split 50 clients into Bottom-25 (lower K=1 AUC) and Top-25 (higher K=1 AUC)
  mid = (len(sorted_df) + 1) // 2
  bottom_df = sorted_df.iloc[:mid].reset_index(drop=True)
  top_df = sorted_df.iloc[mid:].reset_index(drop=True)

  # Individual: Bottom half
  fig, ax = plt.subplots(figsize=(12.0, 4.6))
  _draw_client_bar_panel(
    ax, bottom_df, target_k,
    f"Per-Client AUC Comparison (Lower {len(bottom_df)} Clients by K=1 AUC): K=1 vs. K={target_k}",
    y_lim,
  )
  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, f"fig2_a_clients_bottom{len(bottom_df)}_k{target_k}.png"))
  plt.close()

  # Individual: Top half
  fig, ax = plt.subplots(figsize=(12.0, 4.6))
  _draw_client_bar_panel(
    ax, top_df, target_k,
    f"Per-Client AUC Comparison (Upper {len(top_df)} Clients by K=1 AUC): K=1 vs. K={target_k}",
    y_lim,
  )
  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, f"fig2_b_clients_top{len(top_df)}_k{target_k}.png"))
  plt.close()

  # Combined 2-row figure
  fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.8))
  _draw_client_bar_panel(
    axes[0], bottom_df, target_k,
    f"(a) Lower {len(bottom_df)} Clients (Sorted by K=1 AUC): Baseline (K=1) vs. K-Means (K={target_k})",
    y_lim,
  )
  _draw_client_bar_panel(
    axes[1], top_df, target_k,
    f"(b) Upper {len(top_df)} Clients (Sorted by K=1 AUC): Baseline (K=1) vs. K-Means (K={target_k})",
    y_lim,
  )
  plt.tight_layout(h_pad=2.2)
  plt.savefig(os.path.join(combined_dir, f"fig2_client_comparison_k{target_k}.png"))
  plt.close()


def _prepare_pca_payload(fpath, target_k):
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

  rng = np.random.default_rng(42)

  def subsample(arr, limit):
    if len(arr) <= limit:
      return arr
    idx = rng.choice(len(arr), limit, replace=False)
    return arr[idx]

  norm_all = np.vstack([tr_2d, norm_2d]) if len(norm_2d) > 0 else tr_2d
  x_lo, x_hi = np.percentile(norm_all[:, 0], [1, 99])
  y_lo, y_hi = np.percentile(norm_all[:, 1], [1, 99])

  x_lo = min(float(x_lo), float(k1_2d[:, 0].min()), float(km_2d[:, 0].min()))
  x_hi = max(float(x_hi), float(k1_2d[:, 0].max()), float(km_2d[:, 0].max()))
  y_lo = min(float(y_lo), float(k1_2d[:, 1].min()), float(km_2d[:, 1].min()))
  y_hi = max(float(y_hi), float(k1_2d[:, 1].max()), float(km_2d[:, 1].max()))

  x_pad = max((x_hi - x_lo) * 0.22, 0.5)
  y_pad = max((y_hi - y_lo) * 0.22, 0.5)
  xlim = (x_lo - x_pad, x_hi + x_pad)
  ylim = (y_lo - y_pad, y_hi + y_pad)

  in_box = (
    (abn_2d[:, 0] >= xlim[0]) & (abn_2d[:, 0] <= xlim[1]) &
    (abn_2d[:, 1] >= ylim[0]) & (abn_2d[:, 1] <= ylim[1])
  )

  return {
    "tr_p": subsample(tr_2d, 1000),
    "norm_p": subsample(norm_2d, 600),
    "abn_p": subsample(abn_2d, 1000),
    "abn_zoom": subsample(abn_2d[in_box], 1000),
    "k1_2d": k1_2d,
    "km_2d": km_2d,
    "var_ratio": var_ratio,
    "xlim": xlim,
    "ylim": ylim,
  }


def _draw_pca_full(ax, payload, title, target_k):
  ax.scatter(payload["abn_p"][:, 0], payload["abn_p"][:, 1], s=8, alpha=0.25,
             color="#e74c3c", label="Attack (Test)")
  ax.scatter(payload["tr_p"][:, 0], payload["tr_p"][:, 1], s=10, alpha=0.45,
             color="#3498db", label="Normal (Train)")
  ax.scatter(payload["norm_p"][:, 0], payload["norm_p"][:, 1], s=10, alpha=0.45,
             color="#2ecc71", label="Normal (Test)")
  ax.scatter(payload["k1_2d"][:, 0], payload["k1_2d"][:, 1], s=140, marker="X",
             color="black", edgecolors="white", linewidths=1.2, zorder=5,
             label="K=1 Centroid")
  ax.scatter(payload["km_2d"][:, 0], payload["km_2d"][:, 1], s=165, marker="*",
             color="#f1c40f", edgecolors="black", linewidths=0.8, zorder=6,
             label=f"K={target_k} Centroids")
  ax.set_title(title, fontsize=10)
  ax.set_xlabel(f"PC1 ({payload['var_ratio'][0]:.1f}%)")
  ax.set_ylabel(f"PC2 ({payload['var_ratio'][1]:.1f}%)")
  ax.legend(fontsize=7.5, loc="best")


def _draw_pca_zoom(ax, payload, title, target_k):
  if len(payload["abn_zoom"]) > 0:
    ax.scatter(payload["abn_zoom"][:, 0], payload["abn_zoom"][:, 1], s=12, alpha=0.35,
               color="#e74c3c", label="Attack (In-View)")
  ax.scatter(payload["tr_p"][:, 0], payload["tr_p"][:, 1], s=14, alpha=0.5,
             color="#3498db", label="Normal (Train)")
  ax.scatter(payload["norm_p"][:, 0], payload["norm_p"][:, 1], s=14, alpha=0.5,
             color="#2ecc71", label="Normal (Test)")
  ax.scatter(payload["k1_2d"][:, 0], payload["k1_2d"][:, 1], s=170, marker="X",
             color="black", edgecolors="white", linewidths=1.3, zorder=5,
             label="K=1 Centroid")
  ax.scatter(payload["km_2d"][:, 0], payload["km_2d"][:, 1], s=200, marker="*",
             color="#f1c40f", edgecolors="black", linewidths=0.9, zorder=6,
             label=f"K={target_k} Centroids")
  ax.set_xlim(payload["xlim"])
  ax.set_ylim(payload["ylim"])
  ax.set_title(title, fontsize=10)
  ax.set_xlabel(f"PC1 ({payload['var_ratio'][0]:.1f}%)")
  ax.set_ylabel(f"PC2 ({payload['var_ratio'][1]:.1f}%)")
  ax.legend(fontsize=7.5, loc="best")


def plot_latent_pca(result_dir, client_df, target_k, fig_dir, combined_dir):
  latent_dir = os.path.join(result_dir, "latents")
  npz_files = glob.glob(os.path.join(latent_dir, "run0_*.npz"))
  if not npz_files:
    return

  df = client_df.copy()
  delta_col = f"delta_k{target_k}_vs_k1_pp"
  if delta_col not in df.columns:
    df[delta_col] = (df[f"k{target_k}_mean"] - df["k1_mean"]) * 100.0

  # Select 4 roles strictly by criterion (duplicates allowed for transparency)
  roles = [
    ("1_top_k1", "Top Baseline (K=1)", df.loc[df["k1_mean"].idxmax()]),
    ("2_bottom_k1", "Bottom Baseline (K=1)", df.loc[df["k1_mean"].idxmin()]),
    ("3_max_improved", "Max Improved", df.loc[df[delta_col].idxmax()]),
    ("4_worst_change", "Worst Change / Least Improved", df.loc[df[delta_col].idxmin()]),
  ]

  fig_comb, axes_comb = plt.subplots(2, 4, figsize=(22.0, 9.4))

  for col_idx, (slug, role_label, row_info) in enumerate(roles):
    cname = row_info["client"]
    fpath = os.path.join(latent_dir, f"run0_{cname}.npz")
    if not os.path.exists(fpath):
      axes_comb[0, col_idx].axis("off")
      axes_comb[1, col_idx].axis("off")
      continue

    payload = _prepare_pca_payload(fpath, target_k)
    short_c = format_client_name(cname)
    k1_auc = float(row_info.get("k1_mean", np.nan))
    kt_auc = float(row_info.get(f"k{target_k}_mean", np.nan))
    d_pp = float(row_info.get(delta_col, np.nan))
    auc_note = f"(K=1: {k1_auc:.4f}, K={target_k}: {kt_auc:.4f}, Δ: {d_pp:+.2f}%p)"

    full_title = f"[Full View] {role_label}: {short_c}\n{auc_note}"
    zoom_title = f"[Zoomed Normal Region] {role_label}: {short_c}\n{auc_note}"

    # Individual Full View
    fig_ind, ax_ind = plt.subplots(figsize=(6.2, 4.8))
    _draw_pca_full(ax_ind, payload, full_title, target_k)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"fig3_{slug}_full_k{target_k}.png"))
    plt.close(fig_ind)

    # Individual Zoomed View
    fig_ind, ax_ind = plt.subplots(figsize=(6.2, 4.8))
    _draw_pca_zoom(ax_ind, payload, zoom_title, target_k)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"fig3_{slug}_zoom_k{target_k}.png"))
    plt.close(fig_ind)

    # Combined 2x4 Overview
    _draw_pca_full(axes_comb[0, col_idx], payload, full_title, target_k)
    _draw_pca_zoom(axes_comb[1, col_idx], payload, zoom_title, target_k)

  plt.tight_layout(w_pad=2.0, h_pad=2.2)
  fig_comb.savefig(os.path.join(combined_dir, f"fig3_latent_pca_k{target_k}.png"))
  plt.close(fig_comb)


def _draw_fig4_a(ax, summary_k, title):
  ks = summary_k["k"].values
  x = np.arange(len(ks))
  width = 0.36
  enc_ms = summary_k["encode_ms_mean"].values
  score_ms = summary_k["score_ms_mean"].values

  ax.bar(x - width / 2, enc_ms, width=width, color="#2980b9", label="SAE Encoding (ms)")
  b2 = ax.bar(x + width / 2, score_ms, width=width, color="#e67e22", label="Centroid Scoring (ms)")

  # Annotate constant SAE encoding time once to avoid 15-bar text collision
  mean_enc = float(np.mean(enc_ms))
  ax.text(
    len(ks) / 2.0 - 0.5, mean_enc * 1.04,
    f"SAE Encoding: {mean_enc:.1f} ms (constant across K)",
    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1f618d",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#ebf5fb", edgecolor="#85c1e9", alpha=0.9),
  )

  # Compact rotated scoring values without unit
  for bar in b2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + mean_enc * 0.01, f"{h:.2f}",
            ha="center", va="bottom", fontsize=6.5, rotation=90)

  ax.set_xticks(x)
  ax.set_xticklabels([str(k) for k in ks])
  ax.set_ylim(0, max(enc_ms.max(), score_ms.max()) * 1.32)
  ax.set_xlabel("Number of Centroids (K)")
  ax.set_ylabel("Mean Inference Time per Client (ms)")
  ax.set_title(title)
  ax.legend(loc="upper center", ncol=2)


def _draw_fig4_b(ax, summary_k, title):
  ks = summary_k["k"].values
  x = np.arange(len(ks))
  score_ms = summary_k["score_ms_mean"].values

  b3 = ax.bar(x, score_ms, width=0.55, color="#e67e22", label="Centroid Scoring (ms)")
  for bar in b3:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}",
            ha="center", va="bottom", fontsize=7.8)  # Numeric only; unit is in Y-axis label

  ax.set_xticks(x)
  ax.set_xticklabels([str(k) for k in ks])
  ax.set_ylim(0, max(score_ms.max() * 1.24, 0.1))
  ax.set_xlabel("Number of Centroids (K)")
  ax.set_ylabel("Centroid Scoring Time (ms)")
  ax.set_title(title)
  ax.legend(loc="upper left")


def plot_latency(summary_k, fig_dir, combined_dir):
  # Individual: (a) Total inference breakdown
  fig, ax = plt.subplots(figsize=(6.4, 4.4))
  _draw_fig4_a(ax, summary_k, "Total Inference Latency Breakdown")
  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, "fig4_a_total_latency.png"))
  plt.close()

  # Individual: (b) Centroid distance scoring overhead
  fig, ax = plt.subplots(figsize=(6.4, 4.4))
  _draw_fig4_b(ax, summary_k, "Centroid Distance Scoring Overhead")
  plt.tight_layout()
  plt.savefig(os.path.join(fig_dir, "fig4_b_scoring_overhead.png"))
  plt.close()

  # Combined overview
  fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
  _draw_fig4_a(axes[0], summary_k, "(a) Total Inference Latency Breakdown")
  _draw_fig4_b(axes[1], summary_k, "(b) Centroid Distance Scoring Overhead")
  plt.tight_layout(w_pad=2.6)
  plt.savefig(os.path.join(combined_dir, "fig4_latency_overhead.png"))
  plt.close()


def _draw_fig5_auc(ax, cross_df, target_k, title):
  x = np.arange(len(cross_df))
  width = 0.25

  b1 = ax.bar(x - width, cross_df["auc_k1"], width, yerr=cross_df["auc_k1_std"],
              capsize=3, color="#7f8c8d", label="Baseline (K=1)")
  b2 = ax.bar(x, cross_df["auc_kt"], width, yerr=cross_df["auc_kt_std"],
              capsize=3, color="#2980b9", label=f"Fixed Default (K={target_k})")
  b3 = ax.bar(x + width, cross_df["auc_best"], width, yerr=cross_df["auc_best_std"],
              capsize=3, color="#27ae60", label="Scenario Best (K*)")

  low_min = float((cross_df["auc_k1"] - cross_df["auc_k1_std"]).min())
  y_min = max(0.90, np.floor((low_min - 0.01) * 100) / 100.0)
  y_max = 1.026  # Headroom for upper-center 3-column legend
  ax.set_ylim(y_min, y_max)

  for i, bar in enumerate(b1):
    top = float(cross_df["auc_k1"].iloc[i] + cross_df["auc_k1_std"].iloc[i])
    ax.text(bar.get_x() + bar.get_width() / 2, top + 0.0015,
            f"{cross_df['auc_k1'].iloc[i]:.4f}", ha="center", va="bottom", fontsize=7.0)
  for i, bar in enumerate(b2):
    top = float(cross_df["auc_kt"].iloc[i] + cross_df["auc_kt_std"].iloc[i])
    ax.text(bar.get_x() + bar.get_width() / 2, top + 0.0015,
            f"{cross_df['auc_kt'].iloc[i]:.4f}", ha="center", va="bottom", fontsize=7.0)
  for i, bar in enumerate(b3):
    top = float(cross_df["auc_best"].iloc[i] + cross_df["auc_best_std"].iloc[i])
    bk = int(cross_df["best_k"].iloc[i])
    ax.text(bar.get_x() + bar.get_width() / 2, top + 0.0015,
            f"{cross_df['auc_best'].iloc[i]:.4f}\n(K*={bk})",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e8449")

  ax.set_xticks(x)
  ax.set_xticklabels(cross_df["label"])
  ax.set_ylabel("Final ROC-AUC")
  ax.set_title(title)
  ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.0)


def _draw_fig5_fpr(ax, cross_df, target_k, title):
  x = np.arange(len(cross_df))
  width = 0.25

  b1 = ax.bar(x - width, cross_df["fpr_k1_pct"], width,
              color="#7f8c8d", label="Baseline (K=1)")
  b2 = ax.bar(x, cross_df["fpr_kt_pct"], width,
              color="#2980b9", label=f"Fixed Default (K={target_k})")
  b3 = ax.bar(x + width, cross_df["fpr_best_pct"], width,
              color="#27ae60", label="Scenario Best (K*)")

  max_fpr = float(cross_df["fpr_k1_pct"].max())
  ax.set_ylim(0, max_fpr * 1.28)

  for i, bar in enumerate(b1):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + max_fpr * 0.015,
            f"{h:.2f}%", ha="center", va="bottom", fontsize=7.2)
  for i, bar in enumerate(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + max_fpr * 0.015,
            f"{h:.2f}%", ha="center", va="bottom", fontsize=7.2)
  for i, bar in enumerate(b3):
    h = bar.get_height()
    bk = int(cross_df["best_k"].iloc[i])
    ax.text(bar.get_x() + bar.get_width() / 2, h + max_fpr * 0.015,
            f"{h:.2f}%\n(K*={bk})", ha="center", va="bottom",
            fontsize=7.2, fontweight="bold", color="#1e8449")

  ax.set_xticks(x)
  ax.set_xticklabels(cross_df["label"])
  ax.set_ylabel("FPR @ TPR 95% (%)")
  ax.set_title(title)
  ax.legend(loc="upper right", frameon=True, fontsize=8.5)


def plot_cross_scenario(results_root, target_k):
  scenario_specs = [
    ("noniid_10clients", "Non-IID\n(10 Clients)"),
    ("iid_10clients", "IID\n(10 Clients)"),
    ("iid_50clients", "IID\n(50 Clients)"),
    ("noniid_50clients", "Non-IID\n(50 Clients)"),
  ]

  rows = []
  for folder, label in scenario_specs:
    csv_path = os.path.join(results_root, folder, "summary_by_k.csv")
    if not os.path.exists(csv_path):
      print(f"[WARN] Missing summary_by_k.csv for {folder}: {csv_path}")
      continue
    sk = pd.read_csv(csv_path)
    r_k1 = sk[sk["k"] == 1].iloc[0]
    r_kt = sk[sk["k"] == target_k].iloc[0]
    sub_km = sk[sk["k"] >= 2]
    r_best = sub_km.loc[sub_km["final_auc_mean"].idxmax()]

    rows.append({
      "scenario": folder,
      "label": label,
      "auc_k1": float(r_k1["final_auc_mean"]),
      "auc_k1_std": float(r_k1["final_auc_std"]),
      "auc_kt": float(r_kt["final_auc_mean"]),
      "auc_kt_std": float(r_kt["final_auc_std"]),
      "best_k": int(r_best["k"]),
      "auc_best": float(r_best["final_auc_mean"]),
      "auc_best_std": float(r_best["final_auc_std"]),
      "fpr_k1_pct": float(r_k1["fpr_at_tpr95_mean"]) * 100.0,
      "fpr_kt_pct": float(r_kt["fpr_at_tpr95_mean"]) * 100.0,
      "fpr_best_pct": float(r_best["fpr_at_tpr95_mean"]) * 100.0,
      "delta_kt_pp": float(r_kt["delta_final_auc_pp"]),
      "delta_best_pp": float(r_best["delta_final_auc_pp"]),
    })

  if not rows:
    print("[WARN] No scenario summaries found for cross-scenario plotting.")
    return

  cross_df = pd.DataFrame(rows)
  out_dir = os.path.join(results_root, "cross_scenario_figures")
  combined_dir = os.path.join(out_dir, "combined")
  os.makedirs(combined_dir, exist_ok=True)
  cross_df.to_csv(os.path.join(out_dir, "cross_scenario_summary.csv"), index=False)

  # Individual: (a) ROC-AUC comparison
  fig, ax = plt.subplots(figsize=(7.2, 4.8))
  _draw_fig5_auc(ax, cross_df, target_k,
                 f"Cross-Scenario ROC-AUC: K=1 vs. Fixed K={target_k} vs. Scenario Best K*")
  plt.tight_layout()
  plt.savefig(os.path.join(out_dir, "fig5_a_cross_scenario_auc.png"))
  plt.close()

  # Individual: (b) FPR@TPR95 comparison
  fig, ax = plt.subplots(figsize=(7.2, 4.8))
  _draw_fig5_fpr(ax, cross_df, target_k,
                 f"Cross-Scenario FPR@TPR95: K=1 vs. Fixed K={target_k} vs. Scenario Best K*")
  plt.tight_layout()
  plt.savefig(os.path.join(out_dir, "fig5_b_cross_scenario_fpr.png"))
  plt.close()

  # Combined overview
  fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
  _draw_fig5_auc(axes[0], cross_df, target_k,
                 f"(a) ROC-AUC: Baseline vs. Fixed K={target_k} vs. Best K*")
  _draw_fig5_fpr(axes[1], cross_df, target_k,
                 f"(b) FPR@TPR95: Baseline vs. Fixed K={target_k} vs. Best K*")
  plt.tight_layout(w_pad=2.8)
  plt.savefig(os.path.join(combined_dir, "fig5_cross_scenario_summary.png"))
  plt.close()

  print(f"\nSaved cross-scenario summary and fig5 to: {out_dir}")


def main():
  parser = argparse.ArgumentParser(description="Analyze & Plot FedMSE K-Means Results")
  parser.add_argument("--result_dir", type=str, default=None,
                      help="Directory containing client_k_metrics.csv")
  parser.add_argument("--cross_scenario_dir", type=str, default=None,
                      help="Root results directory containing all 4 scenario folders for fig5")
  parser.add_argument("--target_k", type=int, default=3,
                      help="Highlighted fixed default K for client comparison, PCA, and fig5")
  args = parser.parse_args()

  if not args.result_dir and not args.cross_scenario_dir:
    parser.error("Provide at least one of --result_dir or --cross_scenario_dir.")

  if args.result_dir:
    csv_path = os.path.join(args.result_dir, "client_k_metrics.csv")
    df = pd.read_csv(csv_path)
    final_df = df[df["is_final_round"] == True].copy()
    conv_df = get_converged_best_df(df)

    fig_dir = os.path.join(args.result_dir, "figures")
    combined_dir = os.path.join(fig_dir, "combined")
    os.makedirs(combined_dir, exist_ok=True)

    summary_k = summarize_by_k(final_df, conv_df)
    summary_client = summarize_by_client(final_df, args.target_k)

    summary_k.to_csv(os.path.join(args.result_dir, "summary_by_k.csv"), index=False)
    summary_client.to_csv(os.path.join(args.result_dir, "summary_by_client.csv"), index=False)

    plot_k_sensitivity(summary_k, final_df, fig_dir, combined_dir)
    plot_client_comparison(summary_client, args.target_k, fig_dir, combined_dir)
    plot_latent_pca(args.result_dir, summary_client, args.target_k, fig_dir, combined_dir)
    plot_latency(summary_k, fig_dir, combined_dir)

    print("\n=== Summary by K ===")
    cols = ["k", "final_auc_mean", "final_auc_std", "delta_final_auc_pp",
            "worst_client_auc_mean", "fpr_at_tpr95_mean", "wcss_mean",
            "silhouette_mean", "paired_ttest_p_client", "score_ms_mean"]
    print(summary_k[cols].to_string(index=False))
    print(f"\nSaved summaries and figures to: {args.result_dir}")

  if args.cross_scenario_dir:
    plot_cross_scenario(args.cross_scenario_dir, args.target_k)


if __name__ == "__main__":
  main()
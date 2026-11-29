import time
import numpy as np
import torch
from sklearn.metrics import roc_curve, auc, average_precision_score
from Model.KMeansCentroid import KMeansOneClassClassifier


class KMeansEvaluator:
  """Single-pass encoder extractor + multi-K evaluation module."""

  def __init__(self, model, k_list=(1, 2, 3, 4, 5, 7), random_state=42):
    self.model = model
    self.k_list = list(k_list)
    self.random_state = random_state
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  def _sync_cuda(self):
    if self.device.type == "cuda":
      torch.cuda.synchronize()

  @staticmethod
  def _compute_metrics(y_true, scores):
    if not np.all(np.isfinite(scores)):
      scores = np.nan_to_num(scores)
    if len(np.unique(y_true)) < 2:
      return np.nan, np.nan, np.nan

    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = float(auc(fpr, tpr))
    pr_auc = float(average_precision_score(y_true, scores))

    idx_95 = np.where(tpr >= 0.95)[0]
    fpr_at_tpr95 = float(fpr[idx_95[0]]) if len(idx_95) > 0 else 1.0
    return roc_auc, pr_auc, fpr_at_tpr95

  def extract_latents(self, train_loader, test_loader):
    self.model.eval()
    train_latents = []
    test_latents = []
    test_labels = []

    with torch.no_grad():
      for batch_input in train_loader:
        latent, _, _ = self.model(batch_input[0].to(self.device))
        train_latents.append(latent)
      train_latent = torch.cat(train_latents, dim=0).cpu().numpy()

      self._sync_cuda()
      t0 = time.perf_counter()
      for batch_input in test_loader:
        latent, _, _ = self.model(batch_input[0].to(self.device))
        test_latents.append(latent)
        test_labels.append(batch_input[1])
      self._sync_cuda()
      encode_time_ms = (time.perf_counter() - t0) * 1000.0

      test_latent = torch.cat(test_latents, dim=0).cpu().numpy()
      test_label = torch.cat(test_labels, dim=0).cpu().numpy()

    return train_latent, test_latent, test_label, encode_time_ms

  def evaluate_all_k(self, train_loader, test_loader):
    train_latent, test_latent, test_label, encode_time_ms = self.extract_latents(
      train_loader, test_loader
    )

    k_results = {}
    for k in self.k_list:
      clf = KMeansOneClassClassifier(n_clusters=k, random_state=self.random_state)
      clf.fit(train_latent)

      t0 = time.perf_counter()
      scores = clf.get_density(test_latent)
      score_time_ms = (time.perf_counter() - t0) * 1000.0

      roc_auc, pr_auc, fpr95 = self._compute_metrics(test_label, scores)
      k_results[k] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr_at_tpr95": fpr95,
        "wcss": clf.wcss_,
        "silhouette": clf.silhouette_,
        "encode_time_ms": encode_time_ms,
        "fit_time_ms": clf.fit_time_ms_,
        "score_time_ms": score_time_ms,
        "n_train": int(len(train_latent)),
        "n_test": int(len(test_latent)),
      }

    return k_results, train_latent, test_latent, test_label
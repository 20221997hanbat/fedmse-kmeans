import time
import numpy as np
import scipy.spatial
from sklearn import preprocessing
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class KMeansOneClassClassifier:
  """Multi-centroid one-class classifier extending FedMSE Centroid."""

  def __init__(self, n_clusters=1, threshold=0.5, metric="euclidean",
               random_state=42, n_init=10):
    self.n_clusters = int(n_clusters)
    self.threshold = threshold
    self.metric = metric
    self.random_state = random_state
    self.n_init = n_init
    self.scaler = preprocessing.StandardScaler()  # Match original Centroid.py scaling
    self.centroids = None
    self.abs_threshold = None
    self.wcss_ = np.nan
    self.silhouette_ = np.nan
    self.fit_time_ms_ = 0.0

  def fit(self, X):
    start_t = time.perf_counter()
    X_scaled = self.scaler.fit_transform(X)
    n_samples = X_scaled.shape[0]
    n_unique = int(np.unique(X_scaled, axis=0).shape[0])  # Guard against duplicate rows
    eff_k = min(self.n_clusters, max(1, n_unique))

    if eff_k == 1:
      self.centroids = np.zeros((1, X_scaled.shape[1]), dtype=np.float64)  # Origin centroid
      self.wcss_ = float(np.sum(np.square(X_scaled)))  # Exact K=1 inertia
      self.silhouette_ = np.nan  # Undefined for a single cluster
    else:
      km = KMeans(
        n_clusters=eff_k,
        init="k-means++",
        n_init=self.n_init,
        random_state=self.random_state,
      )
      labels = km.fit_predict(X_scaled)
      self.centroids = km.cluster_centers_
      self.wcss_ = float(km.inertia_)

      n_labels = int(np.unique(labels).size)
      if 2 <= n_labels < n_samples:
        sample_size = min(2000, n_samples)  # Cap sample size for fast evaluation
        try:
          self.silhouette_ = float(
            silhouette_score(X_scaled, labels, sample_size=sample_size,
                             random_state=self.random_state)
          )
        except ValueError:
          self.silhouette_ = np.nan  # Fallback if subsampling yields a single cluster
      else:
        self.silhouette_ = np.nan

    dists = self.get_density(X_scaled, scale=False)
    self.abs_threshold = float(np.percentile(dists, 100 * self.threshold))
    self.fit_time_ms_ = (time.perf_counter() - start_t) * 1000.0
    return self

  def get_density(self, X, scale=True):
    if scale:
      X = self.scaler.transform(X)
    dists = scipy.spatial.distance.cdist(X, self.centroids, metric=self.metric)
    return np.min(dists, axis=1)  # Minimum distance to K normal centroids

  def predict(self, X):
    dists = self.get_density(X)
    return dists > self.abs_threshold
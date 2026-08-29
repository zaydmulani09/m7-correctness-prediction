"""Geometric / novelty features (family C). The confidence model NEVER
receives the raw embedding -- only these 8 scalar distance/density
measurements, fit exclusively on each classifier's own calibration
(validation) embeddings, never test/OOD data (verified by
tests/test_leakage.py and scripts/audit_experiment.py)."""
import torch


class GeometryReference:
    """Fit ONLY on calibration (classifier-validation) embeddings + labels."""

    def __init__(self, calib_emb: torch.Tensor, calib_labels: torch.Tensor, eps: float = 1e-6):
        self.eps = eps
        self.calib_emb = calib_emb  # [M, 128], kept for nearest-prototype / kNN lookups
        classes = sorted(calib_labels.unique().tolist())
        self.classes = classes
        self.centroids = torch.stack([calib_emb[calib_labels == c].mean(dim=0) for c in classes])  # [C, 128]

        centered = calib_emb - calib_emb.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
        cov = cov + eps * torch.eye(cov.shape[0])
        self.cov_inv = torch.linalg.inv(cov)  # shared (tied) covariance, standard Mahalanobis-OOD practice

    def mahalanobis(self, x: torch.Tensor, centroid: torch.Tensor) -> torch.Tensor:
        diff = x - centroid  # [N, 128]
        return torch.sqrt(torch.clamp((diff @ self.cov_inv * diff).sum(dim=-1), min=0.0))

    def compute(self, emb: torch.Tensor, predicted_class_idx: torch.Tensor, knn_k: int) -> torch.Tensor:
        """emb: [N, 128] penultimate embeddings. predicted_class_idx: [N]
        classifier predictions (0-9), mapped to centroid row index."""
        n = emb.shape[0]
        centroids = self.centroids  # [C, 128]
        class_to_row = {c: i for i, c in enumerate(self.classes)}
        pred_rows = torch.tensor([class_to_row.get(int(p), 0) for p in predicted_class_idx])

        # (1) Mahalanobis to predicted-class centroid
        pred_centroid = centroids[pred_rows]
        maha_pred = self.mahalanobis(emb, pred_centroid)

        # all-centroid Euclidean/Mahalanobis distances for the rest
        euclid_all = torch.cdist(emb, centroids)  # [N, C]
        maha_all = torch.stack([self.mahalanobis(emb, centroids[i].unsqueeze(0).expand(n, -1)) for i in range(len(self.classes))], dim=1)  # [N, C]

        # (2) Euclidean to nearest training prototype (single calibration point, not centroid)
        proto_dists = torch.cdist(emb, self.calib_emb)  # [N, M] -- can be large but MNIST-scale is fine
        nearest_proto = proto_dists.min(dim=1).values

        # (3) cosine distance to nearest class centroid
        emb_n = emb / (emb.norm(dim=-1, keepdim=True) + self.eps)
        cent_n = centroids / (centroids.norm(dim=-1, keepdim=True) + self.eps)
        cos_sim_all = emb_n @ cent_n.T  # [N, C]
        cos_dist_nearest = (1.0 - cos_sim_all.max(dim=-1).values)

        # (4) Euclidean distance to predicted-class centroid
        euclid_pred = euclid_all.gather(1, pred_rows.unsqueeze(1)).squeeze(1)

        # (5) Euclidean distance to nearest centroid (any class)
        euclid_nearest = euclid_all.min(dim=-1).values

        # (6) relative distance: dist(predicted) / dist(nearest alternative), using Euclidean centroid distances
        masked = euclid_all.clone()
        masked.scatter_(1, pred_rows.unsqueeze(1), float("inf"))
        nearest_alt = masked.min(dim=-1).values
        relative_dist = euclid_pred / (nearest_alt + self.eps)

        # (7) k-NN local density: mean distance to k nearest calibration embeddings
        k = min(knn_k, self.calib_emb.shape[0])
        knn_dists, _ = torch.topk(proto_dists, k, dim=1, largest=False)
        knn_density = knn_dists.mean(dim=1)

        # (8) density-normalized distance
        density_norm_dist = maha_pred / (knn_density + self.eps)

        return torch.stack([
            maha_pred, nearest_proto, cos_dist_nearest, euclid_pred, euclid_nearest,
            relative_dist, knn_density, density_norm_dist,
        ], dim=1)


GEOMETRY_NAMES = [
    "mahalanobis_predicted", "nearest_prototype_euclidean", "cosine_dist_nearest_centroid",
    "euclidean_predicted_centroid", "euclidean_nearest_centroid", "relative_distance",
    "knn_density", "density_normalized_distance",
]
GEOMETRY_DIM = len(GEOMETRY_NAMES)
assert GEOMETRY_DIM == 8

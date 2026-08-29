import torch

from src.confidence.behavior import BEHAVIOR_DIM, compute_behavior_features
from src.confidence.ensemble import ENSEMBLE_DIM, compute_ensemble_features, compute_ensemble_outputs
from src.confidence.feature_families import FULL_DIM, select_family
from src.confidence.geometry import GEOMETRY_DIM, GeometryReference
from src.models.classifier import SmallCNN


def make_model():
    torch.manual_seed(0)
    m = SmallCNN()
    m.eval()
    return m


def test_dims():
    assert BEHAVIOR_DIM == 38
    assert ENSEMBLE_DIM == 9
    assert GEOMETRY_DIM == 8
    assert FULL_DIM == 55


def test_behavior_features_shape_and_finite():
    model = make_model()
    images = torch.rand(10, 1, 28, 28)
    cfg = {"weak_gaussian": {"sigma": 0.05}, "weak_translation": {"pixels": 1}, "weak_pad_crop": {"pixels": 2}}
    feats = compute_behavior_features(model, images, cfg, seed=1)
    assert feats.shape == (10, 38)
    assert torch.isfinite(feats).all()


def test_ensemble_features_shape_and_finite():
    models = [make_model() for _ in range(3)]
    images = torch.rand(10, 1, 28, 28)
    probs, logits = compute_ensemble_outputs(models, images)
    assert probs.shape == (3, 10, 10)
    feats = compute_ensemble_features(probs, logits)
    assert feats.shape == (10, 9)
    assert torch.isfinite(feats).all()


def test_ensemble_full_agreement_gives_zero_disagreement():
    model = make_model()
    models = [model, model, model]  # identical model x3 -> perfect agreement
    images = torch.rand(6, 1, 28, 28)
    probs, logits = compute_ensemble_outputs(models, images)
    feats = compute_ensemble_features(probs, logits)
    variation_ratio = feats[:, 3]
    assert torch.allclose(variation_ratio, torch.zeros(6), atol=1e-6)


def test_geometry_fit_only_on_calibration_data():
    torch.manual_seed(0)
    calib_emb = torch.rand(50, 128)
    calib_labels = torch.randint(0, 10, (50,))
    ref = GeometryReference(calib_emb, calib_labels)
    assert ref.calib_emb.shape == (50, 128)
    assert ref.centroids.shape[1] == 128
    # geometry computation must accept NEW (test-like) embeddings without refitting
    new_emb = torch.rand(5, 128)
    new_pred = torch.randint(0, 10, (5,))
    geom = ref.compute(new_emb, new_pred, knn_k=10)
    assert geom.shape == (5, 8)
    assert torch.isfinite(geom).all()


def test_geometry_predicted_class_zero_distance_case():
    torch.manual_seed(0)
    calib_emb = torch.rand(30, 128)
    calib_labels = torch.arange(30) % 10
    ref = GeometryReference(calib_emb, calib_labels)
    # querying exactly at a centroid should give ~0 distance to that predicted class
    centroid0 = ref.centroids[0].unsqueeze(0)
    pred = torch.tensor([ref.classes[0]])
    geom = ref.compute(centroid0, pred, knn_k=5)
    assert geom[0, 3].item() < 1e-4  # euclidean_predicted_centroid


def test_select_family_dims():
    x = torch.rand(4, 55)
    assert select_family(x, "behavior_only").shape == (4, 38)
    assert select_family(x, "geometry_only").shape == (4, 8)
    assert select_family(x, "ensemble_only").shape == (4, 9)
    assert select_family(x, "full").shape == (4, 55)
    assert select_family(x, "behavior_geometry").shape == (4, 46)

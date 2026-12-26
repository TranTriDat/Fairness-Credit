"""A5 (part 1) - Model registry.

Four models spanning the course: a floor (Dummy), an interpretable GLM
(Class 8), a flexible tree ensemble, and a neural network (Class 13).
Each is wrapped in Pipeline(preprocessor, classifier) so that scaling /
encoding are re-fitted inside every CV fold (no leakage).
"""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C
from .features import build_preprocessor


def _classifier(name: str, seed: int):
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=3000)
    if name == "hgb":
        return HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                              early_stopping=False, random_state=seed)
    if name == "mlp":
        # MLP has no class_weight -> balanced sample_weight is passed at fit time
        return MLPClassifier(early_stopping=True, validation_fraction=0.1,
                             n_iter_no_change=10, max_iter=300, random_state=seed)
    raise ValueError(name)


PARAM_GRIDS = {
    "dummy": {},
    "logreg": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    "hgb": {"clf__learning_rate": [0.03, 0.1], "clf__max_depth": [3, 6]},
    "mlp": {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]},
}


def make_pipeline(name: str, feature_set: str, seed: int = C.SEED, params: dict | None = None):
    pipe = Pipeline([("pre", build_preprocessor(feature_set)), ("clf", _classifier(name, seed))])
    if params:
        pipe.set_params(**params)
    return pipe


def fit_params(name: str, y: np.ndarray, extra_weight: np.ndarray | None = None) -> dict:
    """Fit-time kwargs. MLP gets balanced sample weights; any model can be
    given extra (e.g. reweighing) weights, multiplied in."""
    w = None
    if name == "mlp":
        w = compute_sample_weight("balanced", y)
    if extra_weight is not None:
        w = extra_weight if w is None else w * extra_weight
    return {} if w is None else {"clf__sample_weight": w}

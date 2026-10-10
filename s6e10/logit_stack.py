"""Frozen, CPU-only meta learner; its inputs must be fit-safe base predictions."""
import warnings
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CS = (0.01, 0.1, 1.0, 10.0)
CLIP = 1e-6
META_COLUMNS = ('lgb_equal_mean', 'cat_numeric', 'cat_crosses')


@dataclass(frozen=True)
class StackProtocol:
    meta_folds: int = 3
    meta_seed: int = 271828

    def __post_init__(self):
        if type(self.meta_folds) is not int or self.meta_folds < 2:
            raise ValueError('At least two label-independent meta folds required')
        if type(self.meta_seed) is not int or not 0 <= self.meta_seed < 2**31:
            raise ValueError('Invalid meta seed')

    def to_dict(self):
        return dict(asdict(self), C_grid=list(CS), clip=CLIP, columns=list(META_COLUMNS),
                    penalty='l2', solver='lbfgs', max_iter=2000, tol=1e-8,
                    scaler_scope='meta training only', threads=1,
                    C_tie_break='first C in fixed order; strongest regularization')


def logits(pred):
    p = np.asarray(pred)
    if p.ndim != 2 or p.shape[1] != len(META_COLUMNS) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite three-column probabilities')
    p = np.clip(p.astype(np.float64), CLIP, 1-CLIP)
    return np.log(p) - np.log1p(-p)


def fit_stack(pred, labels, C):
    if C not in CS:
        raise ValueError('C must belong to the frozen grid')
    labels = np.asarray(labels)
    if labels.shape != (len(pred),) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError('Both binary classes are required for meta training')
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=C, penalty='l2', solver='lbfgs', max_iter=2000, tol=1e-8, random_state=42))
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(logits(pred), labels)
    lr = model[-1]
    if not np.array_equal(lr.classes_, [0, 1]) or not np.isfinite(lr.coef_).all() or not np.isfinite(lr.intercept_).all():
        raise ValueError('Invalid converged meta model')
    return model


def stack_predict(model, pred):
    with threadpool_limits(limits=1):
        return model.predict_proba(logits(pred))[:, 1].astype(np.float64)


def stack_state(model):
    scaler, lr = model[0], model[-1]
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                coefficients=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
                n_iter=int(lr.n_iter_[0]))

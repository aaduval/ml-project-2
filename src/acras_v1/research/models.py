"""Typed window models: P(class) per window, with predict_proba = P(PROP) for the headline path.

Both read their typed targets with `typed_targets` in `fit`; `fit_targets` takes them given
(bool [n, 3] in TYPED order). `classes` names the columns of `predict_proba_all`;
`n_train_pos` counts each class's training windows after a fit (0: the runner reports no
metrics for that head); `settings` holds the pre-registered settings every run records.
Research models are never saved.
"""

import dataclasses
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.utils.class_weight import compute_sample_weight
from torch.nn import functional as F

from acras_v1.config import CFG, Config
from acras_v1.dataset import WindowArrays, WindowSet
from acras_v1.models.cnn import CnnModel
from acras_v1.models.features import window_features
from acras_v1.research.targets import CLASSES, TYPED, single_class, typed_targets

log = logging.getLogger(__name__)

_PROP = CLASSES.index("PROP")
_HGB_MAX_ITER = 300  # BaselineModel's


def _prop_targets(train: WindowSet, present: np.ndarray) -> np.ndarray:
    """bool [n, 3] in TYPED order with PROP = train.y, as the binary models train PROP."""
    y = np.column_stack([train.y.astype(bool), present[:, 1:]])
    n_prop = int(y[:, 0].sum())
    if n_prop in (0, len(y)):
        raise ValueError(f"the PROP head needs both classes; got {n_prop} PROP, "
                         f"{len(y) - n_prop} other")
    return y


def _prop_vs_rest_loss(raw: np.ndarray, k: int, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean binomial log-loss of P(class k) from HGB raw scores ([n] binary, [n, K]):
    BaselineModel's validation loss when there are two classes."""
    raw = np.column_stack([np.zeros(len(raw)), raw]) if raw.ndim == 1 else raw
    lse = logsumexp(raw, axis=1)
    log_p, log_q = raw[:, k] - lse, logsumexp(np.delete(raw, k, axis=1), axis=1) - lse
    return float(np.average(-(y * log_p + (1 - y) * log_q), weights=w))


class TypedBaselineModel:
    """4-class HistGradientBoosting over CLASSES on `window_features`, built to differ from M1
    (BaselineModel) in its objective only.

    As M1: the features and the fill of all-NaN columns; every window is kept, a JET+HELI one
    as HELI (`single_class`); the training weights are M1's balanced PROP-vs-rest weights, so
    a JET or HELI window weighs what an M1 negative weighs (pre-registered: no per-class
    up-weighting); early stopping is sklearn's rule (n_iter_no_change 10, tol 1e-7) on the
    PROP-vs-rest validation log-loss under M1's balanced val weights; random_state is cfg.seed
    (M1 reads CFG.seed). Differs: the multinomial loss over the classes present (one tree per
    class and iteration), and the stop is found on a max_iter fit that is then refit to that
    length (the same trees: nothing is subsampled). With NONE and PROP windows only, it is M1.
    """

    classes = CLASSES

    def __init__(self, cfg: Config = CFG, cache_dir: Path | None = None) -> None:
        self._cfg, self._cache = cfg, cache_dir
        self.settings = {"weights": "M1 balanced PROP-vs-rest; JET/HELI weigh as M1 negatives",
                         "early_stop": "sklearn rule on the PROP-vs-rest val log-loss",
                         "single_class": "PROP>HELI>JET>NONE"}
        self._clf: HistGradientBoostingClassifier | None = None
        self.n_train_pos: dict[str, int] = {}
        self.n_iter_ = 0

    def _hgb(self, max_iter: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(max_iter=max_iter, early_stopping=False,
                                              random_state=self._cfg.seed)

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        self.fit_targets(train, typed_targets(train, self._cfg, self._cache), val)

    def fit_targets(self, train: WindowSet, present: np.ndarray, val: WindowSet) -> None:
        t = single_class(_prop_targets(train, present))
        X, X_val = window_features(train.x), window_features(val.x)
        dead = np.isnan(X).all(axis=0)  # as BaselineModel: sklearn crashes on an all-NaN column
        X, X_val = np.where(dead, 0.0, X), np.where(dead, 0.0, X_val)
        w = compute_sample_weight("balanced", train.y)
        self.n_iter_ = self._stop_iter(X, t, w, X_val, val.y,
                                       compute_sample_weight("balanced", val.y))
        self._clf = self._hgb(self.n_iter_).fit(X, t, sample_weight=w)
        self.n_train_pos = {str(c): int((t == CLASSES.index(c)).sum()) for c in TYPED}
        log.info("typed baseline: %d iterations on %d windows, classes %s", self.n_iter_, len(t),
                 np.bincount(t, minlength=len(CLASSES)).tolist())

    def _stop_iter(self, X: np.ndarray, t: np.ndarray, w: np.ndarray, X_val: np.ndarray,
                   y_val: np.ndarray, w_val: np.ndarray) -> int:
        """The iteration count at which BaselineModel's early stopping would stop on the
        PROP-vs-rest val loss: scores start from the weighted class prior, as sklearn's."""
        probe = self._hgb(_HGB_MAX_ITER).fit(X, t, sample_weight=w)
        k = list(probe.classes_).index(_PROP)
        prior = np.array([np.average(t == c, weights=w) for c in probe.classes_])
        scores = [-_prop_vs_rest_loss(np.tile(np.log(prior), (len(y_val), 1)), k, y_val, w_val)]
        for i, raw in enumerate(probe.staged_decision_function(X_val), start=1):
            scores.append(-_prop_vs_rest_loss(raw, k, y_val, w_val))
            if probe._should_stop(scores):  # sklearn's own rule, as M1 applies it
                return i
        return _HGB_MAX_ITER

    def predict_proba_all(self, x: WindowArrays) -> np.ndarray:
        """float64 [n, 4] in CLASSES order; 0 for a class training never saw."""
        if self._clf is None:
            raise RuntimeError("fit the model first")
        out = np.zeros((len(x), len(CLASSES)))
        if len(x):  # sklearn refuses zero rows
            out[:, self._clf.classes_] = self._clf.predict_proba(window_features(x))
        return out

    def predict_proba(self, x: WindowArrays) -> np.ndarray:
        return self.predict_proba_all(x)[:, _PROP]


@dataclasses.dataclass(frozen=True)
class TypedCnnSettings:
    """The typed CNN's settings, pre-registered (plan section 3) before X9 and recorded in
    every run's output."""

    head_weights: tuple[float, float, float] = (1.0, 0.5, 0.5)  # loss weight per head, TYPED
    pos_weight_cap: float = 20.0  # per head, on the sampled class balance
    # Expected share of each drawn batch by `single_class`: NONE, PROP, JET, HELI. None: every
    # window once per epoch in shuffled order, as CnnModel.
    batch_shares: tuple[float, float, float, float] | None = (2.0, 1.0, 1.0, 0.5)


class TypedCnnModel(CnnModel):
    """CnnModel's trunk with one sigmoid head per class in TYPED (background: all 0).

    Loss: the sum over heads of head_weights times the mean BCE with a capped pos_weight. The
    PROP head's target is train.y, as the binary CnnModel's; JET and HELI targets are the
    multi-label `typed_targets`. Batches are drawn with replacement (a WeightedRandomSampler
    with replacement: len(train) draws per epoch) so their expected class mix is batch_shares,
    and pos_weight is each head's negatives / positives under that draw, capped. The PROP output
    row starts from CnnModel's own initial weights, so head_weights (1, 0, 0) without the
    sampler trains as the binary model does. Early stopping on val PROP AP, as CnnModel.
    """

    classes = TYPED

    def __init__(
        self, cfg: Config = CFG, settings: TypedCnnSettings = TypedCnnSettings(),
        cache_dir: Path | None = None,
    ) -> None:
        super().__init__(cfg)
        old = self._net.head[-1]
        new = torch.nn.Linear(old.in_features, len(self.classes)).to(self._dev)
        with torch.no_grad():
            new.weight[0], new.bias[0] = old.weight[0], old.bias[0]
        self._net.head[-1] = new  # forward's squeeze(1) leaves [b, 3] alone
        self._set, self._cache = settings, cache_dir
        self.settings: dict[str, Any] = dataclasses.asdict(settings)
        self.n_train_pos: dict[str, int] = {}

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        self.fit_targets(train, typed_targets(train, self._cfg, self._cache), val)

    def _draw_weights(self, y: np.ndarray) -> np.ndarray:
        """float64 [n]: each window's draw weight, batch_shares[class] / windows of its class
        (`single_class`); 1 everywhere without a sampler."""
        if self._set.batch_shares is None:
            return np.ones(len(y))
        g = single_class(y)
        return np.asarray(self._set.batch_shares)[g] / np.bincount(g, minlength=len(CLASSES))[g]

    def _pos_weight(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        """float64 [3]: per head, weighted negatives / positives, at most pos_weight_cap (1 for
        a head without positives)."""
        pos, neg = (w[:, None] * y).sum(axis=0), (w[:, None] * ~y).sum(axis=0)
        ratio = np.divide(neg, pos, out=np.ones(len(pos)), where=pos > 0)
        return np.minimum(ratio, self._set.pos_weight_cap)

    def fit_targets(self, train: WindowSet, present: np.ndarray, val: WindowSet) -> None:
        cfg, y = self._cfg, _prop_targets(train, present)
        self.n_train_pos = {str(c): int(k) for c, k in zip(TYPED, y.sum(axis=0), strict=True)}
        for name, k in self.n_train_pos.items():
            if k == 0:
                log.warning("typed cnn: no %s window to learn from", name)
        w = self._draw_weights(y)
        pos_weight = torch.tensor(self._pos_weight(y, w), dtype=torch.float32, device=self._dev)
        head_w = torch.tensor(self._set.head_weights, dtype=torch.float32, device=self._dev)
        target = torch.from_numpy(y.astype(np.float32))
        draw = torch.from_numpy(w)
        log.info("typed cnn: %s, pos_weight %s", self.settings, pos_weight.tolist())
        opt = torch.optim.Adam(self._net.parameters(), lr=cfg.cnn_lr)
        shuffle = torch.Generator().manual_seed(cfg.seed)
        best_ap, best_state, stale = -np.inf, None, 0
        for epoch in range(cfg.cnn_max_epochs):
            self._net.train()
            order = (torch.randperm(len(y), generator=shuffle) if self._set.batch_shares is None
                     else torch.multinomial(draw, len(y), replacement=True, generator=shuffle))
            order, head_loss = order.numpy(), torch.zeros(len(self.classes), device=self._dev)
            for lo in range(0, len(order), cfg.cnn_batch):
                idx = order[lo : lo + cfg.cnn_batch]
                opt.zero_grad()
                per = F.binary_cross_entropy_with_logits(
                    self._net(*self._inputs(train.x, idx)), target[idx].to(self._dev),
                    pos_weight=pos_weight, reduction="none").mean(dim=0)
                (per * head_w).sum().backward()
                opt.step()
                head_loss += per.detach() * len(idx)
            ap = average_precision_score(val.y, self.predict_proba(val.x))
            log.info("typed cnn epoch %d: val PROP AP %.4f, train loss per head %s", epoch + 1,
                     ap, np.round((head_loss / len(order)).tolist(), 4).tolist())
            if ap > best_ap:
                best_ap, stale = ap, 0
                best_state = {k: v.detach().clone() for k, v in self._net.state_dict().items()}
            else:
                stale += 1
                if stale >= cfg.cnn_patience:
                    break
        if best_state is None:
            raise ValueError("typed CNN fit kept no epoch (no finite validation AP)")
        self._net.load_state_dict(best_state)
        log.info("typed cnn: kept the epoch with val PROP AP %.4f (%d train windows)", best_ap,
                 len(y))

    def predict_proba_all(self, x: WindowArrays) -> np.ndarray:
        """float32 [n, 3]: sigmoid of each head, in `classes` order."""
        return super().predict_proba(x).reshape(len(x), len(self.classes))

    def predict_proba(self, x: WindowArrays) -> np.ndarray:
        return self.predict_proba_all(x)[:, 0]

"""Typed window models: P(class) per window, with predict_proba = P(PROP) for the headline path.

Both read their typed targets with `typed_targets` in `fit`; `fit_targets` takes them given.
`classes` names the columns of `predict_proba_all`. Research models are never saved.
"""

import logging

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.nn import functional as F

from acras.config import CFG, Config
from acras.dataset import WindowArrays, WindowSet
from acras.models.cnn import CnnModel
from acras.models.features import window_features
from acras.research.targets import CLASSES, NO_TARGET, typed_targets

log = logging.getLogger(__name__)

_PROP = CLASSES.index("PROP")


class TypedBaselineModel:
    """BaselineModel's HistGradientBoosting on `window_features`, over the 4 CLASSES.

    Windows without a typed target are dropped from training and from early stopping, and so
    are val windows of a class training never saw.
    """

    classes = CLASSES

    def __init__(self, cfg: Config = CFG) -> None:
        self._cfg = cfg
        self._clf = HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=300, early_stopping=True, random_state=cfg.seed
        )

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        self.fit_targets(train, typed_targets(train, self._cfg), val,
                         typed_targets(val, self._cfg))

    def fit_targets(
        self, train: WindowSet, t: np.ndarray, val: WindowSet, t_val: np.ndarray
    ) -> None:
        keep = t != NO_TARGET
        keep_val = np.isin(t_val, np.unique(t[keep]))
        X, X_val = window_features(train.x)[keep], window_features(val.x)[keep_val]
        dead = np.isnan(X).all(axis=0)  # as BaselineModel: sklearn crashes on an all-NaN column
        X, X_val = np.where(dead, 0.0, X), np.where(dead, 0.0, X_val)
        y_val = t_val[keep_val]
        self._clf.fit(X, t[keep], X_val=X_val, y_val=y_val,
                      sample_weight_val=compute_sample_weight(self._clf.class_weight, y_val))
        log.info("typed baseline: %d iterations on %d windows, classes %s", self._clf.n_iter_,
                 int(keep.sum()), np.bincount(t[keep], minlength=len(CLASSES)).tolist())

    def predict_proba_all(self, x: WindowArrays) -> np.ndarray:
        """float64 [n, 4] in CLASSES order; 0 for a class training never saw."""
        out = np.zeros((len(x), len(CLASSES)))
        if len(x):  # sklearn refuses zero rows
            out[:, self._clf.classes_] = self._clf.predict_proba(window_features(x))
        return out

    def predict_proba(self, x: WindowArrays) -> np.ndarray:
        return self.predict_proba_all(x)[:, _PROP]


class TypedCnnModel(CnnModel):
    """CnnModel's trunk with one sigmoid head per class in `classes` (background: all 0).

    Loss: per head, BCE with pos_weight = negatives / positives, averaged over the windows that
    have a target for that head, times `head_weights`. The PROP head's target is train.y, as
    the binary CnnModel's, so it trains on the same windows; JET and HELI targets come from
    the typed targets and windows with NO_TARGET are masked out of those two heads. The PROP
    output row starts from CnnModel's own initial weights, so head_weights (1, 0, 0) trains as
    the binary model does. Early stopping on val PROP AP, as CnnModel.
    """

    classes = CLASSES[1:]  # PROP, JET, HELI

    def __init__(
        self, cfg: Config = CFG, head_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> None:
        super().__init__(cfg)
        old = self._net.head[-1]
        new = nn.Linear(old.in_features, len(self.classes)).to(self._dev)
        with torch.no_grad():
            new.weight[0], new.bias[0] = old.weight[0], old.bias[0]
        self._net.head[-1] = new  # forward's squeeze(1) leaves [b, 3] alone
        self._head_w = torch.tensor(head_weights, dtype=torch.float32, device=self._dev)

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        self.fit_targets(train, typed_targets(train, self._cfg), val)

    def _targets(self, train: WindowSet, t: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(targets, mask), float32 [n, 3] each, in `classes` order."""
        y = [train.y.astype(bool)] + [t == CLASSES.index(c) for c in self.classes[1:]]
        has = [np.ones(len(t), bool)] + [t != NO_TARGET] * (len(self.classes) - 1)
        return (torch.from_numpy(np.stack(y, axis=1).astype(np.float32)),
                torch.from_numpy(np.stack(has, axis=1).astype(np.float32)))

    def fit_targets(self, train: WindowSet, t: np.ndarray, val: WindowSet) -> None:
        cfg = self._cfg
        y, mask = self._targets(train, t)
        n_pos = (y * mask).sum(dim=0)
        n_neg = mask.sum(dim=0) - n_pos
        if n_pos[0] == 0 or n_neg[0] == 0:
            raise ValueError(f"PROP head needs both classes; got {int(n_pos[0])} PROP, "
                             f"{int(n_neg[0])} other")
        for name, k in zip(self.classes, n_pos.tolist(), strict=True):
            if k == 0:
                log.warning("typed cnn: no %s window to learn from", name)
        pos_weight = (n_neg / n_pos.clamp(min=1)).to(self._dev)
        opt = torch.optim.Adam(self._net.parameters(), lr=cfg.cnn_lr)
        shuffle = torch.Generator().manual_seed(cfg.seed)
        best_ap, best_state, stale = -np.inf, None, 0
        for epoch in range(cfg.cnn_max_epochs):
            self._net.train()
            order = torch.randperm(len(y), generator=shuffle).numpy()
            for lo in range(0, len(order), cfg.cnn_batch):
                idx = order[lo : lo + cfg.cnn_batch]
                opt.zero_grad()
                m = mask[idx].to(self._dev)
                per = F.binary_cross_entropy_with_logits(
                    self._net(*self._inputs(train.x, idx)), y[idx].to(self._dev),
                    pos_weight=pos_weight, reduction="none")
                loss = ((per * m).sum(dim=0) / m.sum(dim=0).clamp(min=1) * self._head_w).sum()
                loss.backward()
                opt.step()
            ap = average_precision_score(val.y, self.predict_proba(val.x))
            log.info("typed cnn epoch %d: val PROP AP %.4f", epoch + 1, ap)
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

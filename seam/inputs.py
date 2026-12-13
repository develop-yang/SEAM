from dataclasses import dataclass
import numbers

import numpy as np


def _float_array(value, name, *, allow_bool=False):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} should be a rectangular numeric array') from exc
    numeric = np.issubdtype(array.dtype, np.number)
    if not np.isrealobj(array) or not (numeric or (allow_bool and array.dtype.kind == 'b')):
        raise ValueError(f'{name} should contain real numeric values')
    with np.errstate(over='ignore', invalid='ignore'):
        array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} contains nonfinite values or exceeds float32 range')
    return array


@dataclass
class SemanticInputs:


    semantic: np.ndarray
    views: np.ndarray
    valid: np.ndarray
    agreement: np.ndarray
    initial_aux: np.ndarray
    encoder_snapshots: np.ndarray
    base_affinity: np.ndarray | None = None
    provisional_labels: np.ndarray | None = None
    threshold: float | None = None
    raw_semantic: np.ndarray | None = None

    @classmethod
    def from_value_cache(cls, cache, statistical_features, n_clusters, initial_aux,
                         encoder_snapshots, *, random_state=42):
        from .representation import sample_representation, semantic_views
        from .graph import statistical_embedding, build_base_affinity, partition

        if (isinstance(n_clusters, (bool, np.bool_))
                or not isinstance(n_clusters, numbers.Integral) or n_clusters < 2):
            raise ValueError('n_clusters should be an integer >= 2')
        if (isinstance(random_state, (bool, np.bool_))
                or not isinstance(random_state, numbers.Integral)
                or not 0 <= random_state < 2**32):
            raise ValueError('random_state should be an integer in [0, 2**32)')
        semantic = sample_representation(cache)
        views, valid = semantic_views(cache)
        base, agreement, threshold, _ = build_base_affinity(
            statistical_embedding(statistical_features), semantic, int(n_clusters),
        )
        pseudo = partition(base, int(n_clusters), threshold, int(random_state))
        return cls(semantic, views, valid, agreement, initial_aux,
                   np.asarray(encoder_snapshots), base, pseudo, threshold)

    def validate(self):
        self.semantic = _float_array(self.semantic, 'semantic')
        if self.semantic.ndim != 2:
            raise ValueError('semantic should have shape (samples, embedding_dimension)')
        n, d = self.semantic.shape
        if n < 3 or d < 1:
            raise ValueError('Expected at least three samples and one embedding dimension')
        self.views = _float_array(self.views, 'views')
        if (self.views.ndim != 3 or self.views.shape[:2] != (n, 4)
                or self.views.shape[2] < 1):
            raise ValueError(f'views should have shape ({n}, 4, view_dimension >= 1)')
        valid = np.asarray(self.valid)
        if (valid.shape != (n, 4) or not np.isrealobj(valid)
                or not (np.issubdtype(valid.dtype, np.number) or valid.dtype.kind == 'b')):
            raise ValueError(f'valid should be a boolean mask with shape ({n}, 4)')
        if not np.isfinite(valid).all() or not np.isin(valid, (0, 1)).all():
            raise ValueError('valid should contain only boolean or 0/1 values')
        self.valid = valid.astype(bool, copy=False)
        self.agreement = _float_array(self.agreement, 'agreement', allow_bool=True)
        self.initial_aux = _float_array(self.initial_aux, 'initial_aux')
        self.encoder_snapshots = _float_array(self.encoder_snapshots, 'encoder_snapshots')
        for name, shape in (('agreement', (n, n)), ('initial_aux', (n, d))):
            if getattr(self, name).shape != shape:
                raise ValueError(f'{name} should have shape {shape}')
        if (self.encoder_snapshots.ndim != 3 or self.encoder_snapshots.shape[0] < 1
                or self.encoder_snapshots.shape[1:] != (n, d)):
            raise ValueError(f'encoder_snapshots should have shape (epochs >= 1, {n}, {d})')
        if not np.allclose(self.agreement, self.agreement.T):
            raise ValueError('agreement should be symmetric')
        if np.any((self.agreement < 0) | (self.agreement > 1)):
            raise ValueError('agreement should lie in [0, 1]')
        for name in ('base_affinity', 'raw_semantic'):
            value = getattr(self, name)
            if value is not None:
                value = _float_array(value, name)
                if value.shape != (n, n):
                    raise ValueError(f'{name} should have shape ({n}, {n})')
                if not np.allclose(value, value.T, atol=1e-6):
                    raise ValueError(f'{name} should be symmetric')
                if np.any((value < 0) | (value > 1)):
                    raise ValueError(f'{name} should lie in [0, 1]')
                setattr(self, name, value)
        if self.provisional_labels is not None:
            labels = np.asarray(self.provisional_labels)
            if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError(f'provisional_labels should contain {n} integer cluster identifiers')
            if labels.dtype.kind == 'u' and np.any(labels > np.iinfo(np.int64).max):
                raise ValueError('provisional_labels exceed int64 range')
            self.provisional_labels = labels.astype(np.int64, copy=False)
        if self.threshold is not None:
            if (isinstance(self.threshold, (bool, np.bool_))
                    or not isinstance(self.threshold, numbers.Real)
                    or not np.isfinite(self.threshold)):
                raise ValueError('threshold should be a finite real number')
            self.threshold = float(self.threshold)
        return self

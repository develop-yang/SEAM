"""Prepared semantic inputs accepted by SEAM, without evaluation targets."""
from dataclasses import dataclass
import numpy as np


@dataclass
class SemanticInputs:
    """Four semantic views and outputs of value-level encoder adaptation.

    ``semantic`` is the frozen sample embedding, ``encoder_snapshots`` contains
    the adapted auxiliary sample embeddings at the three training epochs, and
    ``initial_aux`` is the auxiliary representation before adaptation. Targets
    used for evaluation are deliberately outside this data structure.
    """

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
    def from_value_cache(cls,cache,statistical_features,n_clusters,initial_aux,encoder_snapshots,*,random_state=42):
        """Assemble model inputs from described values and SEC-ready feature symbols.

        ``cache`` contains keys, sample-to-value indices and frozen embeddings.
        Statistical field bins should match the value descriptions. No targets
        or ground-truth class identities are used during assembly.
        """
        from .representation import sample_representation,semantic_views
        from .graph import statistical_embedding,build_base_affinity,partition
        semantic=sample_representation(cache)
        views,valid=semantic_views(cache)
        base,agreement,threshold,_=build_base_affinity(statistical_embedding(statistical_features),semantic,n_clusters)
        pseudo=partition(base,n_clusters,threshold,random_state)
        return cls(semantic,views,valid,agreement,initial_aux,np.asarray(encoder_snapshots),base,pseudo,threshold)

    def validate(self):
        self.semantic=np.asarray(self.semantic,dtype=np.float32)
        n,d=self.semantic.shape
        if n<3 or d<1:raise ValueError('Expected at least three samples and one embedding dimension')
        self.views=np.asarray(self.views,dtype=np.float32)
        self.valid=np.asarray(self.valid,dtype=bool)
        self.agreement=np.asarray(self.agreement,dtype=np.float32)
        self.initial_aux=np.asarray(self.initial_aux,dtype=np.float32)
        self.encoder_snapshots=np.asarray(self.encoder_snapshots,dtype=np.float32)
        shapes={'views':(n,4,self.views.shape[-1]),'valid':(n,4),'agreement':(n,n),
                'initial_aux':(n,d),'encoder_snapshots':(3,n,d)}
        for name,shape in shapes.items():
            if getattr(self,name).shape!=shape:raise ValueError(f'{name} should have shape {shape}')
            if not np.isfinite(getattr(self,name)).all():raise ValueError(f'{name} contains nonfinite values')
        if not np.isfinite(self.semantic).all():raise ValueError('semantic contains nonfinite values')
        if not np.allclose(self.agreement,self.agreement.T):raise ValueError('agreement should be symmetric')
        if np.any((self.agreement<0)|(self.agreement>1)):raise ValueError('agreement should lie in [0, 1]')
        for name in ('base_affinity','raw_semantic'):
            value=getattr(self,name)
            if value is not None:
                value=np.asarray(value,dtype=np.float32)
                if value.shape!=(n,n) or not np.isfinite(value).all():raise ValueError(f'Invalid {name}')
                if not np.allclose(value,value.T,atol=1e-6):raise ValueError(f'{name} should be symmetric')
                if np.any((value<0)|(value>1)):raise ValueError(f'{name} should lie in [0, 1]')
                setattr(self,name,value)
        if self.provisional_labels is not None:
            self.provisional_labels=np.asarray(self.provisional_labels,dtype=np.int64)
            if self.provisional_labels.shape!=(n,):raise ValueError('One provisional assignment is required per sample')
        if self.threshold is not None and not np.isfinite(self.threshold):raise ValueError('Invalid graph threshold')
        return self

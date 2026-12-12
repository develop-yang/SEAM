"""Dense SEAM metric learning with cluster-aware consensus and residual gating."""
import random
import numpy as np
import torch
from .consensus import build_consensus
from .inputs import SemanticInputs


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def _edge_similarities(z):
    # Row-wise sums preserve the original residual readout's operation order.
    n,d=z.shape
    rows=np.repeat(np.arange(n),n);cols=np.tile(np.arange(n),n)
    values=np.empty(n*n,dtype=np.float32)
    chunk=max(64,min(50000,80_000_000//max(2*d*4,1)))
    for start in range(0,len(rows),chunk):
        end=min(start+chunk,len(rows))
        values[start:end]=np.sum(z[rows[start:end]]*z[cols[start:end]],axis=1)
    return np.clip(values,0,1).reshape(n,n)


class SEAM:
    """Cluster prepared semantic representations with the SEAM training rules.

    The value encoder is trained separately with ``train_value_encoder`` or its
    saved three-epoch outputs can be supplied through ``SemanticInputs``.
    The estimator learns the consensus coefficient and the residual gate.
    ``fit`` does not accept ground-truth labels.
    """

    def __init__(self,n_clusters,*,random_state=42,steps=30,learning_rate=1e-3,device='cpu'):
        self.n_clusters=int(n_clusters)
        self.random_state=int(random_state)
        self.steps=int(steps)
        self.learning_rate=float(learning_rate)
        self.device=device
        if self.steps<1 or self.learning_rate<=0:raise ValueError('Training steps and learning rate should be positive')

    def _fit_consensus_weight(self,inputs,consensus,labels):
        _seed(self.random_state)
        device=self.device
        z=torch.as_tensor(inputs.semantic,dtype=torch.float32,device=device)
        target_labels=torch.as_tensor(labels,dtype=torch.long,device=device)
        beta=torch.nn.Parameter(torch.zeros((),device=device))
        optimizer=torch.optim.AdamW([beta],lr=self.learning_rate,weight_decay=0)
        generator=torch.Generator(device='cpu').manual_seed(self.random_state)
        trace=[]
        for epoch in range(1,self.steps+1):
            order=torch.randperm(len(labels),generator=generator).numpy()
            optimizer.zero_grad(set_to_none=True);losses=[]
            for start in range(0,len(order),32):
                ids=order[start:start+32]
                if len(ids)<2:continue
                index=torch.as_tensor(ids,dtype=torch.long,device=device)
                semantic=torch.clamp(z[index]@z[index].T,0,1)
                agreement=torch.as_tensor(inputs.agreement[np.ix_(ids,ids)],dtype=torch.float32,device=device)
                local=torch.as_tensor(consensus[np.ix_(ids,ids)],dtype=torch.float32,device=device)
                same=target_labels[index,None]==target_labels[None,index]
                probability=torch.clamp(semantic*(1+agreement)*(1+beta*local),1e-6,1-1e-6)
                active=~torch.eye(len(ids),dtype=torch.bool,device=device)
                loss=torch.nn.functional.binary_cross_entropy(probability[active],same[active].float())
                loss.backward();losses.append(float(loss.detach().cpu()))
            if not losses:raise ValueError('No nontrivial training pairs')
            with torch.no_grad():beta.grad.div_(len(losses))
            torch.nn.utils.clip_grad_norm_([beta],1)
            optimizer.step()
            trace.append({'step':epoch,'loss':float(np.mean(losses)),'weight':float(beta.detach().cpu())})
        return float(beta.detach().cpu()),trace

    def _fit_gate(self,inputs,consensus,labels,raw):
        _seed(self.random_state)
        gate=torch.nn.Parameter(torch.zeros((),dtype=torch.float32,device=self.device))
        optimizer=torch.optim.AdamW([gate],lr=self.learning_rate,weight_decay=0)
        generator=np.random.default_rng(self.random_state)
        deltas=inputs.encoder_snapshots-inputs.initial_aux[None]
        trace=[]
        for epoch in range(1,self.steps+1):
            delta=deltas[min(epoch,3)-1]
            order=np.arange(len(labels));generator.shuffle(order)
            optimizer.zero_grad(set_to_none=True);losses=[]
            for start in range(0,len(order),32):
                ids=order[start:start+32]
                if len(ids)<2:continue
                z0=torch.as_tensor(inputs.semantic[ids],dtype=torch.float32,device=self.device)
                change=torch.as_tensor(delta[ids],dtype=torch.float32,device=self.device)
                z=torch.nn.functional.normalize(z0+gate*change,p=2,dim=1,eps=1e-8)
                semantic=torch.clamp(z@z.T,0,1)
                old=torch.as_tensor(raw[np.ix_(ids,ids)],dtype=torch.float32,device=self.device)
                base=torch.as_tensor(self.base_affinity_[np.ix_(ids,ids)],dtype=torch.float32,device=self.device)
                local=torch.as_tensor(consensus[np.ix_(ids,ids)],dtype=torch.float32,device=self.device)
                base=base*(1+self.consensus_weight_*local)
                ratio=torch.where(old>1e-8,semantic/torch.clamp(old,min=1e-8),torch.ones_like(semantic))
                probability=torch.clamp(base*ratio,1e-6,1-1e-6)
                same=torch.as_tensor(labels[ids,None]==labels[None,ids],dtype=torch.float32,device=self.device)
                active=~torch.eye(len(ids),dtype=torch.bool,device=self.device)
                loss=torch.nn.functional.binary_cross_entropy(probability[active],same[active])
                loss.backward();losses.append(float(loss.detach().cpu()))
            if not losses:raise ValueError('No nontrivial training pairs')
            with torch.no_grad():gate.grad.div_(len(losses))
            torch.nn.utils.clip_grad_norm_([gate],1)
            optimizer.step()
            trace.append({'step':epoch,'loss':float(np.mean(losses)),'gate':float(gate.detach().cpu())})
        value=float(gate.detach().cpu())
        z=inputs.semantic+np.float32(value)*deltas[-1]
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
        return value,z.astype(np.float32),trace

    def fit(self,inputs:SemanticInputs):
        from .graph import select_threshold,partition
        inputs.validate()
        n=len(inputs.semantic)
        if not 1<self.n_clusters<n:raise ValueError('n_clusters should be between 2 and n_samples-1')
        raw=inputs.raw_semantic
        if raw is None:raw=np.clip(inputs.semantic@inputs.semantic.T,0,1).astype(np.float32)
        self.base_affinity_=inputs.base_affinity
        if self.base_affinity_ is None:
            self.base_affinity_=np.clip(raw*(1+inputs.agreement),0,1).astype(np.float32)
            np.fill_diagonal(self.base_affinity_,1)
        self.threshold_=inputs.threshold
        if self.threshold_ is None:self.threshold_=select_threshold(self.base_affinity_,self.n_clusters)
        pseudo=inputs.provisional_labels
        if pseudo is None:pseudo=partition(self.base_affinity_,self.n_clusters,self.threshold_,self.random_state)
        self.provisional_labels_=np.asarray(pseudo,dtype=np.int64)
        self.consensus_,self.consensus_diagnostics_=build_consensus(inputs.views,inputs.valid,self.provisional_labels_)
        self.consensus_weight_,self.consensus_trace_=self._fit_consensus_weight(inputs,self.consensus_,self.provisional_labels_)
        self.gate_,self.embedding_,self.gate_trace_=self._fit_gate(inputs,self.consensus_,self.provisional_labels_,raw)
        calibrated=np.clip(self.base_affinity_*(1+self.consensus_weight_*self.consensus_),0,1).astype(np.float32)
        np.fill_diagonal(calibrated,1)
        semantic=_edge_similarities(self.embedding_)
        ratio=np.ones_like(semantic);active=raw>1e-8
        ratio[active]=semantic[active]/raw[active]
        self.affinity_=np.clip(calibrated*ratio,0,1).astype(np.float32)
        np.fill_diagonal(self.affinity_,1)
        self.labels_=partition(self.affinity_,self.n_clusters,self.threshold_,self.random_state)
        return self

    def fit_predict(self,inputs:SemanticInputs):
        return self.fit(inputs).labels_

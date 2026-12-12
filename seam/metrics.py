"""Evaluation helpers, used only after clustering."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score


def clustering_scores(target,prediction):
    _,a=np.unique(target,return_inverse=True)
    _,b=np.unique(prediction,return_inverse=True)
    size=max(int(a.max()),int(b.max()))+1
    counts=np.zeros((size,size),dtype=np.int64)
    np.add.at(counts,(a,b),1)
    rows,cols=linear_sum_assignment(-counts)
    return {'ARI':float(adjusted_rand_score(a,b)),
            'NMI':float(normalized_mutual_info_score(a,b)),
            'ACC':float(counts[rows,cols].sum()/len(a))}

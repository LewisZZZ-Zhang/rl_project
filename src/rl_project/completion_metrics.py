"""Dependency-free copies of the established completion metrics and original label cohorts.

Copied verbatim from train_completion_probe.py and train_completion_probe_augmented.py;
avoids importing the unrelated Gemma/VFE model for CPU-only linear fits.
"""
import numpy as np

COHORTS=[('endpoint','completion_blind_training_v1','66bc7ff0e1bf292a4774ea3de97e47b8e220d50cfd1d9fa600803bd3a837e1d8'),
         ('intermediate','completion_intermediate_training_v1','4bd7536ce5eb1e1c660be1b4d9941607e20e57234252d967951c80f6e0e38277')]

def metrics(y,score):
    y=np.asarray(y,dtype=bool);score=np.asarray(score,dtype=float)
    positive=score[y];negative=score[~y]
    auc=float(((positive[:,None]>negative[None,:])+.5*(positive[:,None]==negative[None,:])).mean()) if len(positive) and len(negative) else None
    pred=score>=.5
    return dict(n=len(y),positive=int(y.sum()),accuracy=float((pred==y).mean()),
        balanced_accuracy=float(.5*((pred[y]).mean()+(~pred[~y]).mean())) if len(positive) and len(negative) else None,
        auc=auc,mean_positive_score=float(positive.mean()) if len(positive) else None,
        mean_negative_score=float(negative.mean()) if len(negative) else None)

def measured(y,score):
    result=metrics(y,score);y=np.asarray(y,dtype=bool);pred=np.asarray(score)>=.5
    result.update(tp=int((pred&y).sum()),tn=int((~pred&~y).sum()),fp=int((pred&~y).sum()),fn=int((~pred&y).sum()))
    return result

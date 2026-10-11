"""Fit-only numerical normalization and category mapping for the TabM recipe."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from .distance_frequency import build_frequency_pair
from .seed_comparison import REPRESENTATION

FEATURE_RECIPE = dict(
    representation=REPRESENTATION,
    scope='Every TE prior/cross-fit, profile, count, median, mask, quantile and vocabulary uses current fit only.',
    numeric_missing='Fit median; all-missing median0; add missing flags before constant-column masking.',
    constant='Drop imputed numeric/missing-flag columns with no variation in current fit.',
    quantile='Fit all fit rows; at most1000 quantiles, normal output, no subsampling or jitter; outputfloat32.',
    categorical='Observed fit strings mapped1..K; missing/unseen0; fit vocabulary unchanged at transform.',
    binning='Label-free PLE quantiles of normalized fit inputs only; max48bins per numerical feature.')


class TabMPreprocessor:
    def __init__(self, seed=42):
        self.seed=seed

    def fit(self, frame):
        if not len(frame) or not frame.columns.is_unique:
            raise ValueError('Nonempty unique feature columns required')
        self.columns=list(frame.columns)
        self.categorical=[c for c in self.columns if isinstance(frame[c].dtype,pd.CategoricalDtype)]
        self.numeric=[c for c in self.columns if c not in self.categorical]
        raw=frame[self.numeric].to_numpy(dtype=np.float64)
        if not self.numeric or np.isinf(raw).any():
            raise ValueError('Finite numerical inputs required')
        self.medians=frame[self.numeric].median().fillna(0).to_numpy(dtype=np.float64)
        combined=self._combined(raw)
        self.mask=np.ptp(combined,axis=0)>0
        if not self.mask.any():
            raise ValueError('No varying numerical inputs in current fit')
        self.normalizer=QuantileTransformer(n_quantiles=min(1000,len(frame)),output_distribution='normal',
            subsample=None,random_state=self.seed)
        self.normalizer.fit(combined[:,self.mask])
        self.vocabularies={c:sorted(frame[c].dropna().astype(str).unique().tolist()) for c in self.categorical}
        self.cardinalities=[len(self.vocabularies[c])+1 for c in self.categorical]
        return self

    def _combined(self, values):
        return np.column_stack((np.where(np.isnan(values),self.medians,values),np.isnan(values).astype(float)))

    def transform(self, frame):
        if list(frame.columns)!=self.columns:
            raise ValueError('Feature columns/order differ')
        raw=frame[self.numeric].to_numpy(dtype=np.float64)
        if np.isinf(raw).any():
            raise ValueError('Infinite numerical inputs')
        numeric=(self.normalizer.transform(self._combined(raw)[:,self.mask]).astype(np.float32)
                 if len(frame) else np.empty((0,int(self.mask.sum())),dtype=np.float32))
        categorical=np.empty((len(frame),len(self.categorical)),dtype=np.int64)
        for i,column in enumerate(self.categorical):
            mapping={value:j+1 for j,value in enumerate(self.vocabularies[column])}
            categorical[:,i]=frame[column].astype('string').map(mapping).fillna(0).to_numpy(dtype=np.int64)
        if not np.isfinite(numeric).all():
            raise ValueError('Nonfinite normalized inputs')
        return numeric,categorical

    def state(self):
        metadata=dict(seed=self.seed,columns=self.columns,numeric=self.numeric,categorical=self.categorical,
            vocabularies=self.vocabularies,cardinalities=self.cardinalities,recipe=FEATURE_RECIPE)
        arrays=dict(medians=self.medians,mask=self.mask,quantiles=self.normalizer.quantiles_,
                    references=self.normalizer.references_)
        return metadata,arrays


def prepare_tabm_pair(fit,valid,fit_y,seed):
    xfit,xvalid,_=build_frequency_pair(fit,valid,fit.iloc[:0],fit_y,seed)[REPRESENTATION]
    processor=TabMPreprocessor(seed).fit(xfit)
    return processor,processor.transform(xfit),processor.transform(xvalid)

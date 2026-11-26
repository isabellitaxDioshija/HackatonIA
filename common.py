import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans

RAW = ['fixed_acidity','volatile_acidity','citric_acid','residual_sugar','chlorides',
       'free_sulfur_dioxide','total_sulfur_dioxide','density','pH','sulphates','alcohol']

def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering fisicoquimico (sin fuga: solo usa la fila misma)."""
    X = X[RAW].copy()
    X['ratio_acidez_fija_volatil'] = X.fixed_acidity / X.volatile_acidity
    X['prop_so2_libre'] = X.free_sulfur_dioxide / X.total_sulfur_dioxide
    X['alcohol_sobre_densidad'] = X.alcohol / X.density
    X['so2_ligado'] = X.total_sulfur_dioxide - X.free_sulfur_dioxide
    # log1p para variables con cola larga (estabiliza distancias/gradientes)
    for c in ['residual_sugar','chlorides','free_sulfur_dioxide','total_sulfur_dioxide','sulphates','volatile_acidity','so2_ligado']:
        X[c] = np.log1p(X[c])
    X['ratio_acidez_fija_volatil'] = np.log(X['ratio_acidez_fija_volatil'])
    return X

class KMeansDistances(BaseEstimator, TransformerMixin):
    """Anade las distancias a los k centroides (ajustado solo con el fold de train)."""
    def __init__(self, k=6, random_state=0): self.k=k; self.random_state=random_state
    def fit(self, X, y=None):
        self.km_ = KMeans(self.k, n_init=10, random_state=self.random_state).fit(X); return self
    def transform(self, X):
        return np.hstack([X, self.km_.transform(X)])

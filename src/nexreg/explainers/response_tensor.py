from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np

@dataclass
class ResponseTensor:
    X: np.ndarray
    base: np.ndarray
    R: list[np.ndarray]  # R_i[row foreground, col background] = f(x_i, X_-i)

    @classmethod
    def build(cls, model, X: np.ndarray) -> "ResponseTensor":
        X = np.asarray(X, dtype=float)
        n,d=X.shape
        base=np.asarray(model.predict(X),dtype=float).reshape(-1)
        mats=[]
        for j in range(d):
            vals, inv = np.unique(X[:,j], return_inverse=True)
            by_value=np.empty((len(vals),n),dtype=float)
            for u,v in enumerate(vals):
                H=X.copy(); H[:,j]=v
                by_value[u]=np.asarray(model.predict(H),dtype=float).reshape(-1)
            mats.append(by_value[inv])
        return cls(X,base,mats)

    @property
    def n(self): return len(self.base)
    @property
    def d(self): return len(self.R)
    def H(self, j: int) -> np.ndarray:
        return self.R[j] - self.base[None,:]
    def hash(self) -> str:
        h=hashlib.sha256()
        h.update(np.ascontiguousarray(self.X).view(np.uint8)); h.update(np.ascontiguousarray(self.base).view(np.uint8))
        for m in self.R: h.update(np.ascontiguousarray(m).view(np.uint8))
        return h.hexdigest()

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class FeatureWeighter(BaseEstimator, TransformerMixin):
    """
    A transformer that applies a priori scalar weights to specific features.
    
    Parameters
    ----------
    weights : dict, default=None
        A dictionary mapping column names (for DataFrames) or 
        column indices (for NumPy arrays) to their scalar weights.
    """
    def __init__(self, weights=None):
        self.weights = weights

    def fit(self, X, y=None):
        """
        Stateless fit method. Validates initialization and returns self.
        """
        # _is_fitted is a scikit-learn convention to prove the model 
        # has passed through the fit step of a pipeline.
        self._is_fitted_ = True
        return self

    def transform(self, X):
        """
        Applies the scalar weights to the defined features.
        """
        # 1. State Validation
        check_is_fitted(self, '_is_fitted_')
        
        # 2. Bypass Logic
        if self.weights is None or not self.weights:
            return X
            
        # 3. Immutability Principle
        X_transformed = X.copy()
        
        # 4. Type Routing & Matrix Operations
        if isinstance(X_transformed, pd.DataFrame):
            for col, weight in self.weights.items():
                if col in X_transformed.columns:
                    X_transformed[col] = X_transformed[col] * weight
                    
        elif isinstance(X_transformed, np.ndarray):
            for col_idx, weight in self.weights.items():
                if isinstance(col_idx, int) and 0 <= col_idx < X_transformed.shape[1]:
                    X_transformed[:, col_idx] = X_transformed[:, col_idx] * weight
        else:
            raise TypeError("Input must be a Pandas DataFrame or a NumPy array.")
            
        return X_transformed
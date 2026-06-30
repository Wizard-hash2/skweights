import operator
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.utils.validation import check_is_fitted

# Safe mapping to avoid using eval() in production
OPERATOR_MAP = {
    '==': operator.eq,
    '!=': operator.ne,
    '>': operator.gt,
    '<': operator.lt,
    '>=': operator.ge,
    '<=': operator.le
}

class RuleConstraintWrapper(BaseEstimator, MetaEstimatorMixin):
    """
    A meta-estimator that evaluates deterministic business rules before 
    delegating predictions to an underlying supervised machine learning model.
    
    Parameters
    ----------
    estimator : estimator object
        The base scikit-learn estimator (e.g., LogisticRegression).
    rules : list of dict
        A cascade of rules. Format: 
        [{'column': 'age', 'operator': '<', 'value': 18, 'outcome': 0}]
    """
    def __init__(self, estimator, rules=None):
        self.estimator = estimator
        self.rules = rules if rules is not None else []

    def _apply_rules(self, X):
        """
        Internal method to evaluate the rule cascade using vectorized masking.
        Returns a boolean mask of handled rows and their hardcoded predictions.
        """
        n_samples = X.shape[0]
        handled_mask = np.zeros(n_samples, dtype=bool)
        rule_predictions = np.empty(n_samples, dtype=object)

        if not self.rules:
            return handled_mask, rule_predictions

        for rule in self.rules:
            col = rule['column']
            op_func = OPERATOR_MAP[rule['operator']]
            val = rule['value']
            outcome = rule['outcome']

            # Extract the column data safely
            if isinstance(X, pd.DataFrame):
                if col not in X.columns:
                    continue
                col_data = X[col].values
            else:
                # Assume col is an integer index if X is a NumPy array
                if not isinstance(col, int) or col >= X.shape[1]:
                    continue
                col_data = X[:, col]

            # Vectorized condition check (only on rows not yet handled)
            condition_mask = op_func(col_data, val)
            
            # Find rows that meet the condition AND haven't been handled by previous rules
            active_mask = condition_mask & ~handled_mask
            
            # Apply the outcome and update the handled mask
            rule_predictions[active_mask] = outcome
            handled_mask |= active_mask

        return handled_mask, rule_predictions

    def fit(self, X, y):
        """
        Filters out data that triggers deterministic rules, then fits the 
        underlying estimator only on the remaining valid data.
        """
        self.estimator_ = clone(self.estimator)
        
        handled_mask, _ = self._apply_rules(X)
        
        # We only train the model on data that passes the rules
        X_passed = X[~handled_mask]
        y_passed = np.array(y)[~handled_mask]

        if len(X_passed) == 0:
            raise ValueError("All training samples were filtered out by the business rules.")

        self.estimator_.fit(X_passed, y_passed)
        self._is_fitted_ = True
        
        return self

    def predict(self, X):
        """
        Predicts outcomes by first applying rules, then delegating the remainder.
        """
        check_is_fitted(self, '_is_fitted_')
        
        n_samples = X.shape[0]
        final_predictions = np.empty(n_samples, dtype=object)
        
        # 1. Evaluate rules (The Gatekeeper)
        handled_mask, rule_preds = self._apply_rules(X)
        final_predictions[handled_mask] = rule_preds[handled_mask]
        
        # 2. Delegate remainder to the underlying model
        unhandled_mask = ~handled_mask
      
        if np.any(unhandled_mask):
            # Pass only the unhandled rows to the trained estimator
            X_unhandled = X[unhandled_mask] if isinstance(X, pd.DataFrame) else X[unhandled_mask, :]
            model_preds = self.estimator_.predict(X_unhandled)
            final_predictions[unhandled_mask] = model_preds
            
            # 3. ARCHITECTURE FIX: Match the data type of the underlying model!
            final_predictions = final_predictions.astype(model_preds.dtype)
        else:
            # Fallback if every single row was blocked by rules
            final_predictions = final_predictions.astype(type(rule_preds[0]))
        return final_predictions
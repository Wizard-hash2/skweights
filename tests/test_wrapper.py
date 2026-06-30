import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from skweights.wrapper import RuleConstraintWrapper

# ---------------------------------------------------------
# Test 1: The Gatekeeper Intercept (Hard Constraint)
# ---------------------------------------------------------
def test_rule_cascade_blocking():
    # 1. Setup the data
    # Row 0 triggers the rule (laptop=0). Rows 1, 2, and 3 pass.
    df = pd.DataFrame({
        'laptop_status': [0, 1, 1, 1], 
        'experience': [5.0, 2.0, 10.0, 1.0]
    })
    
    # We need multiple classes (0 and 1) in the passing rows 
    # so LogisticRegression doesn't crash during fit().
    y = np.array([1, 1, 0, 0]) 

    # 2. Define the business logic
    rules = [{'column': 'laptop_status', 'operator': '==', 'value': 0, 'outcome': 0}]

    # 3. Initialize and fit the wrapper
    wrapper = RuleConstraintWrapper(estimator=LogisticRegression(), rules=rules)
    wrapper.fit(df, y)

    # 4. Predict
    predictions = wrapper.predict(df)

    # 5. Assertions
    # The first row MUST be 0 because of the rule, completely ignoring 
    # the fact that in the original `y` array it was labeled as 1.
    assert predictions[0] == 0
    # The output shape must perfectly match the input shape
    assert len(predictions) == 4

# ---------------------------------------------------------
# Test 2: NumPy Array Fallback
# ---------------------------------------------------------
def test_numpy_rule_evaluation():
    # Matrix where column 0 is the constraint feature
    X = np.array([
        [0.0, 5.0], # Blocked
        [1.0, 2.0], # Passed
        [1.0, 10.0] # Passed
    ])
    y = np.array([1, 0, 1])

    # Rule checks index 0 instead of a column string
    rules = [{'column': 0, 'operator': '==', 'value': 0.0, 'outcome': 0}]
    
    wrapper = RuleConstraintWrapper(estimator=LogisticRegression(), rules=rules)
    wrapper.fit(X, y)
    
    predictions = wrapper.predict(X)
    
    assert predictions[0] == 0
    assert len(predictions) == 3

# ---------------------------------------------------------
# Test 3: Empty Rules (Standard Estimator Behavior)
# ---------------------------------------------------------
def test_empty_rules_pass_through():
    X = pd.DataFrame({'feature': [1, 2, 3, 4]})
    y = np.array([0, 0, 1, 1])
    
    # Passing no rules should just make it act like a normal LogisticRegression
    wrapper = RuleConstraintWrapper(estimator=LogisticRegression(), rules=[])
    wrapper.fit(X, y)
    
    predictions = wrapper.predict(X)
    assert len(predictions) == 4
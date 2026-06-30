import pytest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from skweights.weighter import FeatureWeighter

# ---------------------------------------------------------
# Test 1: Mathematical Accuracy & Pandas Integration
# ---------------------------------------------------------
def test_pandas_dataframe_weighting():
    # Setup original data
    df = pd.DataFrame({
        'years_experience': [1.0, 2.0, 3.0],
        'age': [25.0, 30.0, 35.0],
        'github_commits': [100.0, 200.0, 300.0]
    })
    
    # We want to double experience and halve commits. Age should be untouched.
    weights = {'years_experience': 2.0, 'github_commits': 0.5}
    weighter = FeatureWeighter(weights=weights)
    
    # Execute
    df_transformed = weighter.fit_transform(df)
    
    # Assertions
    assert list(df_transformed['years_experience']) == [2.0, 4.0, 6.0], "Failed to multiply correctly."
    assert list(df_transformed['github_commits']) == [50.0, 100.0, 150.0], "Failed to multiply fractional weight."
    assert list(df_transformed['age']) == [25.0, 30.0, 35.0], "Untouched column was altered."

# ---------------------------------------------------------
# Test 2: NumPy Array Resilience
# ---------------------------------------------------------
def test_numpy_array_weighting():
    # 3 rows, 3 columns
    X = np.array([
        [1.0, 25.0, 100.0],
        [2.0, 30.0, 200.0],
        [3.0, 35.0, 300.0]
    ])
    
    # Weight index 0 (col 1) by 2.0, index 2 (col 3) by 0.5
    weights = {0: 2.0, 2: 0.5}
    weighter = FeatureWeighter(weights=weights)
    
    X_transformed = weighter.fit_transform(X)
    
    # Assertions using np.testing for safe float comparisons
    np.testing.assert_array_equal(X_transformed[:, 0], np.array([2.0, 4.0, 6.0]))
    np.testing.assert_array_equal(X_transformed[:, 2], np.array([50.0, 100.0, 150.0]))
    np.testing.assert_array_equal(X_transformed[:, 1], np.array([25.0, 30.0, 35.0]))

# ---------------------------------------------------------
# Test 3: The Immutability Principle
# ---------------------------------------------------------
def test_original_data_not_mutated():
    df = pd.DataFrame({'feature_a': [10.0, 20.0]})
    
    weighter = FeatureWeighter(weights={'feature_a': 5.0})
    _ = weighter.fit_transform(df)
    
    # The original dataframe should still have the original values
    assert list(df['feature_a']) == [10.0, 20.0], "Original DataFrame was mutated in place!"

# ---------------------------------------------------------
# Test 4: Pipeline Passthrough (None or Empty Weights)
# ---------------------------------------------------------
def test_empty_weights_passthrough():
    df = pd.DataFrame({'feature_a': [1.0, 2.0]})
    
    # If a developer initiates it without weights, it should just return the data untouched
    weighter = FeatureWeighter(weights=None)
    df_transformed = weighter.fit_transform(df)
    
    assert list(df_transformed['feature_a']) == [1.0, 2.0]

# ---------------------------------------------------------
# Test 5: End-to-End Pipeline Integration
# ---------------------------------------------------------
def test_pipeline_integration_runs():
    X = pd.DataFrame({'feature_a': [1.0, 2.0, 3.0, 4.0], 'feature_b': [4.0, 3.0, 2.0, 1.0]})
    y = np.array([0, 0, 1, 1])
    
    # Build a standard Scikit-learn Pipeline
    pipe = Pipeline([
        ('weighter', FeatureWeighter(weights={'feature_a': 10.0})),
        ('classifier', LogisticRegression())
    ])
    
    # If fit and predict execute without shape or type errors, integration works
    pipe.fit(X, y)
    predictions = pipe.predict(X)
    
    assert len(predictions) == 4
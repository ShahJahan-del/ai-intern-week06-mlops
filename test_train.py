import os
import pandas as pd
from sklearn.model_selection import train_test_split

def test_dataset_loading_and_splitting():
    # 1. Test data download from the official URL
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    df = pd.read_csv(url, sep=';')

    assert df is not None, "The dataset should not be empty"
    assert df.shape[0] > 0, "The dataset should contain rows"

    # 2. Test data binarization
    df['target'] = (df['quality'] >= 6).astype(int)
    assert set(df['target'].unique()).issubset({0, 1}), "Target classes should only be 0 or 1"

    # 3. Test splitting logic
    X = df.drop(columns=['quality', 'target'])
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Check that no rows were lost during the split
    assert len(X_train) + len(X_test) == len(df), "The sum of train and test splits must equal the total rows"

    # Check that test size is approximately 20% (allowing a margin of +/- 1 row for rounding)
    expected_test_size = 0.2 * len(df)
    assert abs(len(X_test) - expected_test_size) <= 1, "Test split should be approximately 20%"
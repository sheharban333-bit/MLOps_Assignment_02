
import os
import pandas as pd
from sklearn.datasets import load_breast_cancer


def prepare_data():
    # Load the breast cancer dataset
    dataset = load_breast_cancer()

    # Create DataFrame with 30 features
    df = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    # Add target column
    df["target"] = dataset.target

    # Check for missing values
    assert df.isnull().sum().sum() == 0, "Dataset contains null values"

    # Check feature count
    assert len(dataset.feature_names) == 30, "Feature count is not 30"

    # Create output directory
    os.makedirs("data/raw", exist_ok=True)

    # Save CSV file
    df.to_csv("data/raw/breast_cancer.csv", index=False)

    print("Dataset prepared successfully!")
    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("Feature count:", len(dataset.feature_names))
    print("Null values:", df.isnull().sum().sum())


if __name__ == "__main__":
    prepare_data()

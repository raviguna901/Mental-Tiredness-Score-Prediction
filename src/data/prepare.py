import yaml
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


def main():
    # Load configuration
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    data_path = params["data"]["raw_path"]
    target = params["data"]["target"]

    # Load dataset
    df = pd.read_csv(data_path)

    print("Dataset shape:", df.shape)

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"]
    )

    # Create output directory
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save datasets
    X_train.to_csv(output_dir / "X_train.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_frame().to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_frame().to_csv(output_dir / "y_test.csv", index=False)

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Data preparation completed.")


if __name__ == "__main__":
    main()
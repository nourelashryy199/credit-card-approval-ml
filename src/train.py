import joblib

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.data import (
    PROJECT_ROOT,
    load_config,
    load_data,
    split_data
)
from src.preprocessing import build_preprocessor


def build_model():
    """Construct the optimised classification pipeline."""
    config = load_config()

    classifier = GradientBoostingClassifier(
        **config["model"]["hyperparameters"]
    )

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", classifier)
    ])


def train_model(X_train, y_train):
    """Train the complete classification pipeline."""
    model = build_model()
    model.fit(X_train, y_train)

    return model


def save_model(model, model_path=None):
    """Persist the fitted pipeline to disk."""
    if model_path is None:
        model_path = PROJECT_ROOT / load_config()["model_path"]

    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    return model_path


def main():
    df = load_data()

    X_dev, X_test, y_dev, y_test = split_data(df)

    print(f"Training samples: {len(X_dev)}")
    print(f"Holdout samples: {len(X_test)}")
    print("Training Gradient Boosting pipeline...")

    model = train_model(X_dev, y_dev)

    model_path = save_model(model)

    print("Training completed successfully.")
    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
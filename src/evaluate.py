import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.data import (
    PROJECT_ROOT,
    load_config,
    load_data,
    split_data
)


def evaluate_model(model, X_test, y_test):
    """Evaluate a fitted pipeline on unseen data."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "average_precision": average_precision_score(y_test, y_proba)
    }


def main():
    config = load_config()
    model_path = PROJECT_ROOT / config["model_path"]

    model = joblib.load(model_path)

    _, X_test, _, y_test = split_data(load_data())

    metrics = evaluate_model(model, X_test, y_test)

    print("\nHoldout Evaluation Results")
    print("-" * 40)

    for metric, value in metrics.items():
        print(f"{metric:<22}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, model.predict(X_test)))


if __name__ == "__main__":
    main()
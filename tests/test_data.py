import pandas as pd
import pytest

from src.data import (
    load_data,
    split_data,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    NUMERICAL_FEATURES
)


@pytest.fixture(scope="module")
def dataset():
    return load_data()

@pytest.mark.integration
def test_dataset_shape(dataset):
    assert dataset.shape == (690, 14)

@pytest.mark.integration
def test_column_names(dataset):
    assert list(dataset.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]

@pytest.mark.integration
def test_target_labels(dataset):
    assert set(dataset[TARGET_COLUMN].unique()) == {0, 1}

@pytest.mark.integration
def test_numerical_dtypes(dataset):
    for feature in NUMERICAL_FEATURES:
        assert pd.api.types.is_numeric_dtype(dataset[feature])

@pytest.mark.integration
def test_split_sizes(dataset):
    X_dev, X_test, y_dev, y_test = split_data(dataset)

    assert X_dev.shape == (552, 13)
    assert X_test.shape == (138, 13)
    assert len(y_dev) == 552
    assert len(y_test) == 138

@pytest.mark.integration
def test_no_partition_overlap(dataset):
    X_dev, X_test, _, _ = split_data(dataset)

    assert set(X_dev.index).isdisjoint(X_test.index)

@pytest.mark.integration
def test_stratification(dataset):
    _, _, y_dev, y_test = split_data(dataset)

    original_ratio = dataset[TARGET_COLUMN].mean()

    assert abs(y_dev.mean() - original_ratio) < 0.01
    assert abs(y_test.mean() - original_ratio) < 0.01

@pytest.mark.integration
def test_split_reproducibility(dataset):
    first_split = split_data(dataset)
    second_split = split_data(dataset)

    for first, second in zip(first_split, second_split):
        assert first.equals(second)

@pytest.mark.unit
def test_invalid_dataset_columns(tmp_path):
    invalid_file = tmp_path / "invalid.data"
    invalid_file.write_text("a,b,c\n")

    with pytest.raises(ValueError, match="Unexpected number"):
        load_data(invalid_file)
# Dataset Documentation

## 1. Overview

This project uses a dataset of historical credit card applications to formulate a supervised binary classification problem. The objective is to predict whether an application was approved or rejected based on its recorded attributes.

## 2. Data Provenance

The dataset was obtained from my previous DataCamp project, *Predicting Credit Card Approvals*, which used a version of the UCI Credit Approval dataset.

Original project:

https://github.com/nourelashryy199/Data-Camp-ML-Projects-

Upstream dataset reference:

https://archive.ics.uci.edu/dataset/27/credit+approval

The dataset used in this repository is a reduced-feature version of the original UCI dataset. Its exact feature correspondence and redistribution terms require further verification.

## 3. Dataset Characteristics

| Property | Value |
|---|---|
| Number of observations | 690 |
| Number of columns | 14 |
| Number of predictor variables | 13 |
| Number of target variables | 1 |
| Learning paradigm | Supervised learning |
| Problem type | Binary classification |
| Data format | Comma-separated, without a header |
| Feature types | Numerical and categorical |
| Missing value representation | `?` |
| Missing value entries | 54 |

## 4. Target Variable

The final column represents the historical application outcome.

| Original label | Encoded label | Interpretation | Count |
|---|---:|---|---:|
| `+` | 1 | Approved | 307 |
| `-` | 0 | Rejected | 383 |

The target encoding establishes approval as the positive class for subsequent model evaluation.

## 5. Directory Structure

- `data/raw/`: Original, unmodified source data.
- `data/processed/`: Derived datasets generated during the machine learning pipeline, where required.

The raw dataset must remain unchanged throughout experimentation. Any transformations must be applied to derived copies or implemented within reproducible preprocessing pipelines.

## 6. Limitations

- The predictor variables are anonymised.
- The dataset is relatively small.
- The exact correspondence between the reduced feature set and the original UCI attributes has not yet been established.
- Historical approval decisions may reflect existing institutional biases.
- Application approval is not equivalent to creditworthiness or repayment probability.
- The dataset cannot be assumed to represent contemporary credit applicants.
- Dataset redistribution terms require verification before publication.

## 7. Intended Use

This project is intended for educational purposes and as a demonstration of end-to-end machine learning engineering practices.

It is not intended to make real-world lending decisions or determine an individual's eligibility for financial products.

Further data quality findings, preprocessing decisions and modelling implications will be documented following exploratory data analysis.
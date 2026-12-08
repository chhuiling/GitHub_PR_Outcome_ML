import gc
import itertools
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

FEATURES_COL = "features"
LABEL_COL = "is_merged"

def extract_feature_names_from_parquet(table, features_col: str, fallback_dim: int) -> list:
    # Get original feature names stored inside pyspark's parquet metadata
    meta = table.schema.metadata or {}
    spark_meta_bytes = meta.get(b"org.apache.spark.sql.parquet.row.metadata")

    if spark_meta_bytes:
        spark_meta = json.loads(spark_meta_bytes.decode("utf-8"))
        for field in spark_meta.get("fields", []):
            if field.get("name") == features_col:
                attrs_dict = field.get("metadata", {}).get("ml_attr", {}).get("attrs", {})
                if attrs_dict:
                    # Flatten and sort feature attributes by their column index
                    attrs = [attr for group in attrs_dict.values() for attr in group]
                    attrs.sort(key=lambda x: x["idx"])
                    return [a["name"] for a in attrs]

    # Fallback names if metadata is missing
    return [f"feature_{i}" for i in range(fallback_dim)]


def load_spark_parquet(path: str, features_col: str = FEATURES_COL, label_col: str = LABEL_COL):
    # Load parquet folder directly into numpy arrays (X, y)
    # Only read the two columns needed to save RAM and time
    table = pq.read_table(path, columns=[features_col, label_col])
    y = table[label_col].to_numpy(zero_copy_only=False).astype(np.int32)

    # Spark saves vectorassembler output as a struct: type (0=sparse, 1=dense), size, indices, values
    vec_col = table[features_col].to_pylist()
    first = vec_col[0]
    n_features = first["size"] if first["type"] == 0 else len(first["values"])

    # Fast path if every row is a dense vector
    if all(v["type"] == 1 for v in vec_col):
        X = np.asarray([v["values"] for v in vec_col], dtype=np.float32)
    else:
        # Handle sparse or mixed vectors by filling a zero matrix
        X = np.zeros((len(vec_col), n_features), dtype=np.float32)
        for i, v in enumerate(vec_col):
            if v["type"] == 1:
                X[i] = v["values"]
            else:
                X[i, v["indices"]] = v["values"]

    feature_names = extract_feature_names_from_parquet(table, features_col, n_features)
    return X, y, feature_names


def evaluate_probabilities(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    # Calculate overall and per class (0 and 1) metrics from predicted probabilities
    # Convert probabilities into binary 0/1 predictions using the threshold
    preds = (probs >= threshold).astype(np.int32)

    # Threshold-independent ranking metrics
    roc_auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)

    # Overall classification metrics
    accuracy = accuracy_score(y_true, preds)
    weighted_f1 = f1_score(y_true, preds, average="weighted", zero_division=0)

    # Per class precision, recall, and F1 for both 0 and 1 class
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, preds, labels=[0, 1], zero_division=0
    )

    return {
        "threshold": round(float(threshold), 4),
        "ROC_AUC": round(float(roc_auc), 4),
        "PR_AUC": round(float(pr_auc), 4),
        "accuracy": round(float(accuracy), 4),
        "weighted_F1": round(float(weighted_f1), 4),
        "precision_class0": round(float(prec[0]), 4),
        "recall_class0": round(float(rec[0]), 4),
        "F1_class0": round(float(f1[0]), 4),
        "precision_class1": round(float(prec[1]), 4),
        "recall_class1": round(float(rec[1]), 4),
        "F1_class1": round(float(f1[1]), 4),
    }


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    # Find the probability cutoff that maximizes class 1 F1 on the validation set
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    denom = precisions[:-1] + recalls[:-1]
    f1_scores = np.divide(
        2 * precisions[:-1] * recalls[:-1],
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    return float(thresholds[int(np.argmax(f1_scores))])


def get_confusion_matrix_df(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    # Return a labeled 2x2 confusion matrix as a pandas DataFrame
    preds = (probs >= threshold).astype(np.int32)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    return pd.DataFrame(
        cm,
        index=["Actual: 0 (not merged)", "Actual: 1 (merged)"],
        columns=["Predicted: 0 (not merged)", "Predicted: 1 (merged)"],
    )
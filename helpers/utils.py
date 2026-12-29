from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)


SEED = 42
# absolute path, so loading works from any working directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# -------------- helpers ----------------
def split_70_15_15(X, y, stratify=False):
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y if stratify else None
    )
    X_test, X_validate, y_test, y_validate = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=SEED, 
        stratify=y_tmp if stratify else None
    )
    return X_train, X_validate, X_test, y_train, y_validate, y_test

#------------ problem1 ----------------------------
def load_housing(path=DATA_DIR / "California_Houses.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["Median_House_Value"])
    y = df["Median_House_Value"]
    return split_70_15_15(X, y)

#------------ problem2 -----------------------
def load_gtzan(path=DATA_DIR / "features_30_sec.csv"):
    df = pd.read_csv(path).drop(columns=["filename", "length"])
    X = df.drop(columns=["label"])
    y = df["label"]
    return split_70_15_15(X, y, stratify=True)

def classification_metrics(y_true, y_pred, name="", show=True):
    acc = accuracy_score(y_true, y_pred)
    # macro: plain average
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    if show:
        print(f"== {name} ==")
        print(f"Accuracy {acc:.4f} | Precision {p:.4f} | Recall {r:.4f} | F1 {f:.4f}")
        print(classification_report(y_true, y_pred, zero_division=0))
    return {"model": name, "accuracy": acc, "precision": p,
            "recall": r, "f1": f,
            "confusion": confusion_matrix(y_true, y_pred)}

def find_elbow(curve):
    n_points = len(curve)
    all_coords = np.vstack((np.arange(n_points), curve)).T

    first_point = all_coords[0]
    line_vec = all_coords[-1] - first_point
    line_vec_norm = line_vec / np.linalg.norm(line_vec)

    vec_from_first = all_coords - first_point
    scalar_proj = np.dot(vec_from_first, line_vec_norm)
    proj_onto_line = np.outer(scalar_proj, line_vec_norm)

    vec_to_line = vec_from_first - proj_onto_line
    dist_to_line = np.linalg.norm(vec_to_line, axis=1)

    return np.argmax(dist_to_line)
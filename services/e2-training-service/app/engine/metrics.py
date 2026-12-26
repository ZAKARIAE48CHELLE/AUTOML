
import logging

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    calinski_harabasz_score,
    cohen_kappa_score,
    davies_bouldin_score,
    explained_variance_score,
    f1_score,
    jaccard_score,
    log_loss,
    matthews_corrcoef,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None
) -> dict[str, float]:
    """Computes classification evaluation metrics, including imbalanced-data and probability metrics."""
    metrics: dict[str, float] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }

    if y_prob is not None:
        classes = np.unique(y_true)
        n_classes = len(classes)
        try:
            if n_classes == 2:
                prob_positive = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] > 1 else y_prob
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, prob_positive)), 4)
                metrics["pr_auc"] = round(float(average_precision_score(y_true, prob_positive)), 4)
                y_bin = (np.asarray(y_true) == classes[1]).astype(int)
                metrics["brier_score"] = round(float(brier_score_loss(y_bin, prob_positive)), 4)
            elif n_classes > 2 and y_prob.ndim == 2:
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr")), 4)
                y_bin = label_binarize(y_true, classes=classes)
                metrics["pr_auc"] = round(float(average_precision_score(y_bin, y_prob, average="macro")), 4)
        except (ValueError, TypeError) as exc:
            logging.getLogger(__name__).debug("ROC/PR AUC unavailable: %s", exc)

        try:
            metrics["log_loss"] = round(float(log_loss(y_true, y_prob, labels=classes)), 4)
        except (ValueError, TypeError) as exc:
            logging.getLogger(__name__).debug("log_loss unavailable: %s", exc)

    return metrics


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> dict[str, float]:
    """Computes standard and percentage regression evaluation metrics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))

    denom_mape = np.where(np.abs(y_t) > 1e-8, np.abs(y_t), 1e-8)
    mape = float(np.mean(np.abs(y_t - y_p) / denom_mape) * 100.0)

    denom_smape = np.maximum(np.abs(y_t) + np.abs(y_p), 1e-8)
    smape = float(np.mean(200.0 * np.abs(y_p - y_t) / denom_smape))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "mse": round(mse, 4),
        "mape": round(mape, 4),
        "smape": round(smape, 4),
    }


def compute_extra_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
    metric_ids: list[str],
) -> dict[str, float]:
    """Computes Admin-declared custom metrics when requested."""
    out: dict[str, float] = {}
    if not metric_ids:
        return out
    is_clf = task in ("classification", "text_classification")
    clf_scorers = {
        "cohen_kappa": lambda: cohen_kappa_score(y_true, y_pred),
        "matthews_corrcoef": lambda: matthews_corrcoef(y_true, y_pred),
        "jaccard": lambda: jaccard_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    reg_scorers = {
        "explained_variance": lambda: explained_variance_score(y_true, y_pred),
        "median_absolute_error": lambda: median_absolute_error(y_true, y_pred),
        "max_error": lambda: max_error(y_true, y_pred),
    }
    scorers = clf_scorers if is_clf else reg_scorers
    for mid in metric_ids:
        fn = scorers.get(mid)
        if fn is not None:
            try:
                out[mid] = round(float(fn()), 4)
            except (ValueError, TypeError) as exc:
                logging.getLogger(__name__).debug("Custom metric %s unavailable: %s", mid, exc)
    return out


def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray
) -> dict[str, float]:
    """Computes internal clustering quality metrics, excluding DBSCAN noise (-1) if needed."""
    X_arr = np.asarray(X, dtype=np.float64)
    lbl_arr = np.asarray(labels)
    mask = lbl_arr != -1
    if int(np.sum(mask)) < 2:
        return {}
    X_valid = X_arr[mask]
    lbl_valid = lbl_arr[mask]
    n_clusters = len(np.unique(lbl_valid))
    if n_clusters < 2 or n_clusters >= len(X_valid):
        return {}

    return {
        "silhouette": round(float(silhouette_score(X_valid, lbl_valid)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_valid, lbl_valid)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_valid, lbl_valid)), 4),
    }


def compute_anomaly_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    k: int = 50,
) -> dict[str, float]:
    """Unsupervised anomaly detection summary (inliers=1, outliers=-1). With the optional label of the split (y_true: 1 = anomaly),
    also average_precision, roc_auc and precision_at_k of the ranking (sklearn scores: the lower, the more abnormal)."""
    lbl_arr = np.asarray(labels)
    if len(lbl_arr) == 0:
        return {}
    outlier_rate = float(np.mean(lbl_arr == -1))
    inlier_rate = float(np.mean(lbl_arr == 1))
    metrics: dict[str, float] = {
        "outlier_rate": round(outlier_rate, 4),
        "inlier_rate": round(inlier_rate, 4),
        "n_outliers": float(int(np.sum(lbl_arr == -1))),
    }
    if scores is not None and len(scores) > 0:
        s_arr = np.asarray(scores, dtype=np.float64)
        metrics["mean_score"] = round(float(np.mean(s_arr)), 4)
        metrics["score_std"] = round(float(np.std(s_arr)), 4)
        if y_true is not None:
            y = np.asarray(y_true, dtype=np.float64)
            known = ~np.isnan(y)
            y, abnormality = y[known], -s_arr[known]
            if len(np.unique(y)) == 2:  # no label, or a single class in this partition: nothing to rank against
                top = np.argsort(-abnormality, kind="stable")[:max(1, min(int(k), len(y)))]
                metrics["average_precision"] = round(float(average_precision_score(y, abnormality)), 4)
                metrics["roc_auc"] = round(float(roc_auc_score(y, abnormality)), 4)
                metrics["precision_at_k"] = round(float(np.mean(y[top])), 4)
    return metrics

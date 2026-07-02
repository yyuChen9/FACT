import warnings

import numpy as np
from sklearn import metrics as skmetrics

warnings.filterwarnings("ignore")


def compute_global_metrics(all_predictions, all_targets):
    """Compute dataset-level metrics from NumPy prediction arrays."""
    threshold = 0.5
    targets = all_targets.flatten()
    predictions = all_predictions.flatten()

    return {
        "mAP": skmetrics.average_precision_score(targets, predictions),
        "f1": skmetrics.f1_score(targets, predictions > threshold, average="micro"),
        "auc": skmetrics.roc_auc_score(targets, predictions),
        "mAR": skmetrics.recall_score(targets, predictions > threshold),
        "mAC": np.mean(np.mean(all_targets == (all_predictions > threshold), axis=1)),
        "kappa": skmetrics.cohen_kappa_score(targets, predictions > threshold),
    }


def compute_local_metrics(all_predictions, all_targets):
    """Compute class-wise metrics from NumPy prediction arrays."""
    threshold = 0.5
    binary_predictions = all_predictions >= threshold
    num_classes = all_targets.shape[1]

    auc = np.zeros(num_classes)
    accuracy = np.zeros(num_classes)
    for index in range(num_classes):
        auc[index] = skmetrics.roc_auc_score(
            all_targets[:, index], all_predictions[:, index]
        )
        accuracy[index] = skmetrics.accuracy_score(
            all_targets[:, index], binary_predictions[:, index]
        )

    return {
        "AP": skmetrics.precision_score(
            all_targets, binary_predictions, average=None
        ),
        "Recall": skmetrics.recall_score(
            all_targets, binary_predictions, average=None
        ),
        "F1": skmetrics.f1_score(all_targets, binary_predictions, average=None),
        "AUC": auc,
        "ACC": accuracy,
    }


def Metrics(all_predictions, all_targets):
    """Return global and class-wise evaluation metrics."""
    return (
        compute_global_metrics(all_predictions, all_targets),
        compute_local_metrics(all_predictions, all_targets),
    )

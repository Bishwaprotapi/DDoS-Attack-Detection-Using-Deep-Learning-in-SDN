import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             average_precision_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score)


def evaluate(y, prob, n_classes=None):
    """y: int labels, prob: [N,C] probabilities. Returns scalar metrics dict + confusion matrix."""
    C = prob.shape[1]; pred = prob.argmax(1)
    labels = np.arange(C)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, labels=labels, average="weighted", zero_division=0)
    m = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
             precision_macro=p, recall_macro=r, f1_macro=f, precision_weighted=pw, recall_weighted=rw,
             f1_weighted=fw, mcc=matthews_corrcoef(y, pred))
    present = np.unique(y)
    try:
        if C == 2:
            m["roc_auc"] = roc_auc_score(y, prob[:, 1]); m["pr_auc"] = average_precision_score(y, prob[:, 1])
        else:
            yo = np.eye(C)[y][:, present]; pr = prob[:, present]
            m["roc_auc"] = roc_auc_score(yo, pr, average="macro")
            m["pr_auc"] = average_precision_score(yo, pr, average="macro")
    except ValueError:
        m["roc_auc"] = m["pr_auc"] = float("nan")
    cm = confusion_matrix(y, pred, labels=labels)
    if C == 2:
        tn, fp, fn, tp = cm.ravel(); m["fpr"] = fp / max(fp + tn, 1); m["fnr"] = fn / max(fn + tp, 1)
    return m, cm

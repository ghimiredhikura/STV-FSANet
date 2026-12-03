from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def classification_metrics(y_true, y_pred, num_classes=3):
    labels = list(range(num_classes))
    return {
        'acc': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

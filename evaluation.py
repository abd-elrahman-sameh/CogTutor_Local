import numpy as np
import pandas as pd


def compute_confusion_matrix_scratch(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def compute_roc_auc_tied_ranks(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    n = len(sorted_scores)

    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_ranks = ranks[order][pos_mask]
    auc = (np.sum(pos_ranks) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_roc_auc_scratch(y_true, y_score):
    return compute_roc_auc_tied_ranks(y_true, y_score)


def evaluate_bkt_sequential(bkt_model, df_eval):
    preds = []
    targets = []
    order_col = "order_id" if "order_id" in df_eval.columns else None

    for _, user_df in df_eval.groupby("user_id", sort=False):
        if order_col is not None:
            user_df = user_df.sort_values(order_col, kind="mergesort")
        mastery_state = {}
        for row in user_df.itertuples(index=False):
            sk = getattr(row, "skill_id")
            y_obs = int(getattr(row, "correct"))
            p_l0, p_t, p_g, p_s = bkt_model.params.get(sk, bkt_model.default_params)
            p_known = mastery_state.get(sk, p_l0)
            p_pred_corr = p_known * (1.0 - p_s) + (1.0 - p_known) * p_g
            preds.append(float(np.clip(p_pred_corr, 1e-6, 1.0 - 1e-6)))
            targets.append(y_obs)
            p_next, _ = bkt_model.step_update(p_known, correct=y_obs, p_t=p_t, p_g=p_g, p_s=p_s)
            mastery_state[sk] = p_next

    return np.asarray(preds, dtype=float), np.asarray(targets, dtype=int)


def compute_classification_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    cm = compute_confusion_matrix_scratch(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    total = max(1, len(y_true))
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)
    roc_auc = compute_roc_auc_scratch(y_true, y_prob)
    brier = float(np.mean((y_prob - y_true) ** 2))

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "brier_score": round(float(brier), 4),
    }


if __name__ == "__main__":
    tie_y = np.array([1, 0, 1, 0, 1, 0])
    tie_s = np.array([0.5, 0.5, 0.8, 0.2, 0.5, 0.5])
    print("Tied-ranks ROC-AUC self-test:", round(compute_roc_auc_scratch(tie_y, tie_s), 6))

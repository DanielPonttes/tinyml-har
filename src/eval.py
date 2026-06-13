import numpy as np
from sklearn.metrics import confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar
import os
from .config import ACTIVITIES, RESULTS_DIR
from .utils import wilson_ci, classification_report_dict, save_results_json

def evaluate_sklearn(model, X_test, y_test):
    """Evaluate sklearn model. Returns (accuracy, predictions, CI, per-class report)."""
    y_pred = model.predict(X_test)
    acc, ci_low, ci_high = wilson_ci(y_test, y_pred)
    per_class = classification_report_dict(y_test, y_pred, ACTIVITIES)
    return {
        'accuracy': acc,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'predictions': y_pred,
        'per_class': per_class,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }

def evaluate_tf_ensemble(models, X_test, y_test):
    """Evaluate ensemble of TF models (average softmax, then argmax). Returns same dict as above."""
    all_probs = []
    for model in models:
        probs = model.predict(X_test, verbose=0)
        all_probs.append(probs)
    mean_probs = np.mean(all_probs, axis=0)
    y_pred = np.argmax(mean_probs, axis=1)

    acc, ci_low, ci_high = wilson_ci(y_test, y_pred)
    per_class = classification_report_dict(y_test, y_pred, ACTIVITIES)
    return {
        'accuracy': acc,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'predictions': y_pred,
        'per_class': per_class,
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }

def compare_models_mcnemar(y_true, y_pred_a, y_pred_b):
    """McNemar's test for paired classifiers. Returns p-value."""
    both_correct = ((y_pred_a == y_true) & (y_pred_b == y_true)).sum()
    a_correct_b_wrong = ((y_pred_a == y_true) & (y_pred_b != y_true)).sum()
    a_wrong_b_correct = ((y_pred_a != y_true) & (y_pred_b == y_true)).sum()
    both_wrong = ((y_pred_a != y_true) & (y_pred_b != y_true)).sum()
    table = [[both_correct, a_correct_b_wrong],
             [a_wrong_b_correct, both_wrong]]
    result = mcnemar(table, exact=True)
    return result.pvalue

def evaluate_all(results, X_test, y_test):
    """Evaluate all trained models and save results."""
    eval_results = {}

    for name in ['dt', 'rf5', 'rf20']:
        if name in results:
            print(f"Evaluating {name}...")
            eval_results[name] = evaluate_sklearn(results[name]['model'], X_test, y_test)
            print(f"  {name}: acc={eval_results[name]['accuracy']:.4f} [{eval_results[name]['ci_low']:.4f}, {eval_results[name]['ci_high']:.4f}]")

    for name in ['mlp', 'cnn']:
        if name in results:
            print(f"Evaluating {name} ensemble...")
            eval_results[name] = evaluate_tf_ensemble(results[name]['models'], X_test, y_test)
            print(f"  {name}: acc={eval_results[name]['accuracy']:.4f} [{eval_results[name]['ci_low']:.4f}, {eval_results[name]['ci_high']:.4f}]")

    # McNemar tests
    model_names = list(eval_results.keys())
    mcnemar_results = {}
    for i, name_a in enumerate(model_names):
        for name_b in model_names[i+1:]:
            pval = compare_models_mcnemar(y_test, eval_results[name_a]['predictions'], eval_results[name_b]['predictions'])
            mcnemar_results[f"{name_a}_vs_{name_b}"] = pval
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
            print(f"  McNemar {name_a} vs {name_b}: p={pval:.4f} {sig}")

    eval_results['mcnemar'] = mcnemar_results

    save_results_json(eval_results, os.path.join(RESULTS_DIR, "eval_results.json"))
    return eval_results

#!/usr/bin/env python3
"""
TinyML HAR — End-to-End Pipeline Runner
========================================
Trains 4 models, evaluates, quantizes, benchmarks, and exports to C.
"""

import sys
import os
import numpy as np

# Ensure package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import SEED, SEEDS, ACTIVITIES, MODELS_DIR, RESULTS_DIR
from src.load_data import load_uci_har, get_train_val_split
from src.train import train_all_models
from src.eval import evaluate_all
from src.quantize import quantize_model_pipeline
from src.benchmark import benchmark_all_models
from src.export_sklearn_to_c import export_all
from src.utils import save_results_json, generate_metrics_table, compute_macs_mlp, compute_macs_cnn
from src.quantize import get_tflite_size, get_tflite_ram

def main():
    print("=" * 70)
    print("TinyML HAR — Low-Power Sensor Classification Pipeline")
    print("=" * 70)

    # ─── 1. Load Data ───────────────────────────────────────────────
    print("\n[1/7] Loading UCI HAR dataset...")
    X_train, X_test, y_train, y_test, subject_train, subject_test = load_uci_har()
    X_train_f32 = X_train.astype(np.float32)
    X_test_f32 = X_test.astype(np.float32)
    y_train_i32 = y_train.astype(np.int32)
    y_test_i32 = y_test.astype(np.int32)

    # Train/Val split (15% of training for validation)
    X_tr, X_val, y_tr, y_val = get_train_val_split(X_train_f32, y_train_i32, val_split=0.15)
    print(f"  Train: {X_tr.shape}, Val: {X_val.shape}, Test: {X_test_f32.shape}")

    # ─── 2. Train Models ───────────────────────────────────────────
    print("\n[2/7] Training models...")
    train_results = train_all_models(X_tr, y_tr, X_val, y_val)
    print("\nTraining Summary:")
    for name, res in train_results.items():
        if 'cv_mean' in res:
            print(f"  {name}: CV acc = {res['cv_mean']:.4f} ± {res['cv_std']:.4f}")

    # ─── 3. Evaluate ────────────────────────────────────────────────
    print("\n[3/7] Evaluating models on test set...")
    eval_results = evaluate_all(train_results, X_test_f32, y_test_i32)

    # ─── 4. Quantize ────────────────────────────────────────────────
    print("\n[4/7] Quantizing MLP + CNN...")
    quant_results = {}

    for name in ['mlp', 'cnn']:
        if name in train_results:
            model = train_results[name]['models'][0]  # best seed model
            print(f"\n--- {name.upper()} Quantization ---")
            quant_results[name] = quantize_model_pipeline(
                model, name, X_tr, y_tr, X_val, y_val, X_test_f32, y_test_i32
            )

    save_results_json(quant_results, os.path.join(RESULTS_DIR, "quant_results.json"))

    # ─── 5. Benchmark ──────────────────────────────────────────────
    print("\n[5/7] Benchmarking inference time...")
    benchmark_results = benchmark_all_models(train_results, X_test_f32)

    # ─── 6. Export to C ─────────────────────────────────────────────
    print("\n[6/7] Exporting models to C...")
    export_all(train_results)

    # ─── 7. Generate Metrics Table ──────────────────────────────────
    print("\n[7/7] Generating metrics table...")
    metrics = {}

    # DT
    if 'dt' in eval_results:
        metrics['Decision Tree'] = {
            'acc_f32_(cv)': float(eval_results['dt']['accuracy']),
            'acc_int8_ptq': '–',
            'acc_int8_qat': '–',
            'params': 0,
            'macs': 0,
            'flash_f32_(kb)': 0.0,
            'flash_int8_(kb)': 0.0,
            'ram_(kb)': 0.0,
            'latency_p50_(ms)': benchmark_results.get('dt', {}).get('p50', 0),
            'latency_p95_(ms)': benchmark_results.get('dt', {}).get('p95', 0),
            'latency_p99_(ms)': benchmark_results.get('dt', {}).get('p99', 0),
            'energy_est_(uj)': 0.0,
            'per_class': eval_results['dt'].get('per_class', {}),
        }

    # RF5
    if 'rf5' in eval_results:
        metrics['Random Forest (5)'] = {
            'acc_f32_(cv)': float(eval_results['rf5']['accuracy']),
            'acc_int8_ptq': '–',
            'acc_int8_qat': '–',
            'params': 0,
            'macs': 0,
            'flash_f32_(kb)': 0.0,
            'flash_int8_(kb)': 0.0,
            'ram_(kb)': 0.0,
            'latency_p50_(ms)': benchmark_results.get('rf5', {}).get('p50', 0),
            'latency_p95_(ms)': benchmark_results.get('rf5', {}).get('p95', 0),
            'latency_p99_(ms)': benchmark_results.get('rf5', {}).get('p99', 0),
            'energy_est_(uj)': 0.0,
            'per_class': eval_results['rf5'].get('per_class', {}),
        }

    # RF20
    if 'rf20' in eval_results:
        metrics['Random Forest (20)'] = {
            'acc_f32_(cv)': float(eval_results['rf20']['accuracy']),
            'acc_int8_ptq': '–',
            'acc_int8_qat': '–',
            'params': 0,
            'macs': 0,
            'flash_f32_(kb)': 0.0,
            'flash_int8_(kb)': 0.0,
            'ram_(kb)': 0.0,
            'latency_p50_(ms)': benchmark_results.get('rf20', {}).get('p50', 0),
            'latency_p95_(ms)': benchmark_results.get('rf20', {}).get('p95', 0),
            'latency_p99_(ms)': benchmark_results.get('rf20', {}).get('p99', 0),
            'energy_est_(uj)': 0.0,
            'per_class': eval_results['rf20'].get('per_class', {}),
        }

    # MLP
    if 'mlp' in eval_results:
        qt = quant_results.get('mlp', {})
        ptq_path = os.path.join(MODELS_DIR, 'mlp_int8_ptq.tflite')
        qat_path = os.path.join(MODELS_DIR, 'mlp_int8_qat.tflite')
        mlp_flash_f32 = qt.get('h5_size', 0) / 1024.0
        mlp_flash_int8 = (get_tflite_size(ptq_path) / 1024.0) if os.path.exists(ptq_path) else 0.0
        mlp_params = train_results['mlp']['models'][0].count_params()
        mlp_ram_kb = qt.get('ptq_ram', 0) / 1024.0
        mlp_e2e = benchmark_results.get('mlp_f32', {})
        mlp_int8 = benchmark_results.get('mlp_int8', {})

        metrics['MLP'] = {
            'acc_f32_(cv)': float(eval_results['mlp']['accuracy']),
            'acc_int8_ptq': float(qt.get('ptq_acc', 0)) if qt.get('ptq_acc') is not None else '–',
            'acc_int8_qat': float(qt.get('qat_acc', 0)) if qt.get('qat_acc') is not None else '–',
            'params': mlp_params,
            'macs': compute_macs_mlp(),
            'flash_f32_(kb)': mlp_flash_f32,
            'flash_int8_(kb)': mlp_flash_int8,
            'ram_(kb)': mlp_ram_kb,
            'latency_p50_(ms)': mlp_e2e.get('p50', 0),
            'latency_p95_(ms)': mlp_e2e.get('p95', 0),
            'latency_p99_(ms)': mlp_e2e.get('p99', 0),
            'energy_est_(uj)': 0.0,
            'per_class': eval_results['mlp'].get('per_class', {}),
        }

    # CNN
    if 'cnn' in eval_results:
        qt = quant_results.get('cnn', {})
        ptq_path = os.path.join(MODELS_DIR, 'cnn_int8_ptq.tflite')
        qat_path = os.path.join(MODELS_DIR, 'cnn_int8_qat.tflite')
        cnn_flash_f32 = qt.get('h5_size', 0) / 1024.0
        cnn_flash_int8 = (get_tflite_size(ptq_path) / 1024.0) if os.path.exists(ptq_path) else 0.0
        cnn_params = train_results['cnn']['models'][0].count_params()
        cnn_ram_kb = qt.get('ptq_ram', 0) / 1024.0
        cnn_e2e = benchmark_results.get('cnn_f32', {})
        cnn_int8 = benchmark_results.get('cnn_int8', {})

        metrics['1D-CNN'] = {
            'acc_f32_(cv)': float(eval_results['cnn']['accuracy']),
            'acc_int8_ptq': float(qt.get('ptq_acc', 0)) if qt.get('ptq_acc') is not None else '–',
            'acc_int8_qat': float(qt.get('qat_acc', 0)) if qt.get('qat_acc') is not None else '–',
            'params': cnn_params,
            'macs': compute_macs_cnn(),
            'flash_f32_(kb)': cnn_flash_f32,
            'flash_int8_(kb)': cnn_flash_int8,
            'ram_(kb)': cnn_ram_kb,
            'latency_p50_(ms)': cnn_e2e.get('p50', 0),
            'latency_p95_(ms)': cnn_e2e.get('p95', 0),
            'latency_p99_(ms)': cnn_e2e.get('p99', 0),
            'energy_est_(uj)': 0.0,
            'per_class': eval_results['cnn'].get('per_class', {}),
        }

    save_results_json(metrics, os.path.join(RESULTS_DIR, "metrics.json"))
    print(generate_metrics_table(metrics, os.path.join(RESULTS_DIR, "metrics_table.md")))

    print("\n" + "=" * 70)
    print("Pipeline complete! Results saved to results/")
    print("=" * 70)

    # Print final summary
    print("\n=== Final Accuracy Summary ===")
    print(f"{'Model':<22} {'Acc':>7}  {'CI Low':>7}  {'CI High':>7}  {'Int8 Acc':>9}")
    print("-" * 58)
    for name, display in [('dt', 'Decision Tree'), ('rf5', 'RF (5 trees)'),
                           ('rf20', 'RF (20 trees)'), ('mlp', 'MLP [64,32]'),
                           ('cnn', '1D-CNN')]:
        if name in eval_results and name != 'mcnemar':
            ev = eval_results[name]
            qt = quant_results.get(name, {})
            int8_acc = qt.get('ptq_acc', qt.get('qat_acc', 'N/A'))
            if isinstance(int8_acc, float):
                int8_str = f"{int8_acc:.4f}"
            else:
                int8_str = str(int8_acc)
            print(f"{display:<22} {ev['accuracy']:.4f}  {ev['ci_low']:.4f}  {ev['ci_high']:.4f}  {int8_str}")

if __name__ == "__main__":
    main()

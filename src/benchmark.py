import time
import numpy as np
import tensorflow as tf
import os
from .config import N_WARMUP, N_BENCH, RESULTS_DIR
from .utils import report_percentiles, save_results_json

def benchmark_sklearn(model, X_sample, batch_size=100):
    """Benchmark sklearn model with warm-up using batched prediction to avoid Python overhead."""
    X_batch = np.tile(X_sample.reshape(1, -1), (batch_size, 1)).astype(np.float32)

    # Warm-up
    for _ in range(N_WARMUP // batch_size + 1):
        model.predict(X_batch)

    latencies = []
    for _ in range(N_BENCH // batch_size):
        t0 = time.perf_counter()
        model.predict(X_batch)
        batch_time = time.perf_counter() - t0
        latencies.append(batch_time / batch_size)  # per-sample time
    return report_percentiles(latencies)

def benchmark_tflite_e2e(tflite_path, X_sample):
    """Benchmark TFLite model end-to-end (set_tensor + invoke + get_tensor) with warm-up."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_idx = input_details[0]['index']
    output_idx = output_details[0]['index']
    
    input_scale = input_details[0]['quantization_parameters']['scales']
    input_zp = input_details[0]['quantization_parameters']['zero_points']
    is_quantized = len(input_scale) > 0 and input_scale[0] != 0.0
    
    X_sample = X_sample.reshape(1, -1)
    if is_quantized:
        scale = input_scale[0]
        zp = input_zp[0]
        input_data = np.clip(np.round(X_sample / scale + zp), -128, 127).astype(np.int8)
    else:
        input_data = X_sample.astype(np.float32)
    
    # Warm-up
    for _ in range(N_WARMUP):
        interpreter.set_tensor(input_idx, input_data)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_idx)
    
    # Benchmark end-to-end (set_tensor + invoke + get_tensor)
    latencies = []
    for _ in range(N_BENCH):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_idx, input_data)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_idx)
        latencies.append(time.perf_counter() - t0)
    
    e2e_results = report_percentiles(latencies)

    # Benchmark invoke-only for model-intrinsic latency
    interpreter.set_tensor(input_idx, input_data)  # pre-set
    invoke_latencies = []
    for _ in range(N_BENCH):
        t0 = time.perf_counter()
        interpreter.invoke()
        invoke_latencies.append(time.perf_counter() - t0)
    
    e2e_results['invoke_p50'] = float(np.percentile(np.array(invoke_latencies) * 1000, 50))
    e2e_results['invoke_p95'] = float(np.percentile(np.array(invoke_latencies) * 1000, 95))
    return e2e_results

def benchmark_all_models(train_results, X_test):
    """Benchmark all models: sklearn DT/RF, TF MLP/CNN (float32 + int8 variants)."""
    from .config import MODELS_DIR
    
    benchmark_results = {}
    sample = X_test[0]  # use first test sample for consistent benchmarking
    
    for name, key in [('Decision Tree', 'dt'), ('Random Forest 5', 'rf5'), ('Random Forest 20', 'rf20')]:
        if key in train_results:
            print(f"Benchmarking {name}...")
            benchmark_results[key] = benchmark_sklearn(train_results[key]['model'], sample)
            print(f"  p50={benchmark_results[key]['p50']:.3f} ms, p95={benchmark_results[key]['p95']:.3f} ms")
    
    for name, key in [('MLP', 'mlp'), ('CNN', 'cnn')]:
        if key in train_results:
            print(f"Benchmarking {name} float32...")
            model = train_results[key]['models'][0]  # first seed model
            
            # Save and benchmark via TFLite (not eager mode) for fair comparison
            tmp_path = os.path.join(MODELS_DIR, f"_benchmark_{key}.tflite")
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_f32 = converter.convert()
            with open(tmp_path, 'wb') as f:
                f.write(tflite_f32)
            
            benchmark_results[f"{key}_f32"] = benchmark_tflite_e2e(tmp_path, sample)
            print(f"  p50={benchmark_results[f'{key}_f32']['p50']:.3f} ms, p95={benchmark_results[f'{key}_f32']['p95']:.3f} ms")
            
            # Benchmark int8 PTQ variant
            ptq_path = os.path.join(MODELS_DIR, f"{key}_int8_ptq.tflite")
            if os.path.exists(ptq_path):
                print(f"Benchmarking {name} int8 PTQ...")
                benchmark_results[f"{key}_int8"] = benchmark_tflite_e2e(ptq_path, sample)
                print(f"  p50={benchmark_results[f'{key}_int8']['p50']:.3f} ms, p95={benchmark_results[f'{key}_int8']['p95']:.3f} ms")
    
    save_results_json(benchmark_results, os.path.join(RESULTS_DIR, "benchmark_results.json"))
    
    # Cleanup temporary benchmark files
    for key in ['mlp', 'cnn']:
        tmp = os.path.join(MODELS_DIR, f"_benchmark_{key}.tflite")
        if os.path.exists(tmp):
            os.unlink(tmp)
    
    return benchmark_results

import numpy as np
import tensorflow as tf
import os
from .config import SEED, N_CALIBRATION_BATCHES, CALIBRATION_BATCH_SIZE, MODELS_DIR, RESULTS_DIR

def representative_data_gen(X_train, batch_size=1, n_batches=200, seed=SEED):
    """Generate representative dataset from training data for PTQ calibration."""
    rng = np.random.RandomState(seed)
    n_samples = len(X_train)
    for _ in range(n_batches):
        idx = rng.randint(0, n_samples)
        sample = X_train[idx:idx+batch_size].astype(np.float32)
        yield [sample]

def convert_to_tflite_dynamic(model, save_path):
    """Dynamic range quantization (float32 weights -> int8, float32 activations)."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(save_path, 'wb') as f:
        f.write(tflite_model)
    return tflite_model

def convert_to_tflite_int8_ptq(model, X_train, save_path, per_channel=True):
    """Full integer quantization (PTQ) - weights + activations to int8."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_data_gen(X_train, batch_size=1, n_batches=N_CALIBRATION_BATCHES)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.float32  # float32 output for Softmax
    # Per-channel quantization reduces Conv error ~30-50%
    converter._experimental_disable_per_channel = not per_channel
    tflite_model = converter.convert()
    with open(save_path, 'wb') as f:
        f.write(tflite_model)
    return tflite_model

def convert_to_tflite_qat(model, X_train, y_train, X_val, y_val, save_path, epochs=10):
    """Quantization-Aware Training fallback."""
    import tensorflow_model_optimization as tfmot
    
    q_aware_model = tfmot.quantization.keras.quantize_model(model)
    q_aware_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    q_aware_model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=epochs,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    converter = tf.lite.TFLiteConverter.from_keras_model(q_aware_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.inference_output_type = tf.float32
    tflite_model = converter.convert()
    with open(save_path, 'wb') as f:
        f.write(tflite_model)
    return tflite_model

def evaluate_tflite_accuracy(tflite_path, X, y):
    """Evaluate int8 TFLite model accuracy on full dataset."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_idx = input_details[0]['index']
    output_idx = output_details[0]['index']
    
    # Check if model is quantized (has non-zero scale)
    input_scale = input_details[0]['quantization_parameters']['scales']
    input_zp = input_details[0]['quantization_parameters']['zero_points']
    
    is_quantized = len(input_scale) > 0 and input_scale[0] != 0.0
    
    correct = 0
    for i in range(len(X)):
        if is_quantized:
            scale = input_scale[0]
            zp = input_zp[0]
            sample_int8 = np.clip(np.round(X[i] / scale + zp), -128, 127).astype(np.int8)
            interpreter.set_tensor(input_idx, sample_int8.reshape(1, -1))
        else:
            interpreter.set_tensor(input_idx, X[i:i+1].astype(np.float32))
        interpreter.invoke()
        output = interpreter.get_tensor(output_idx)
        correct += (np.argmax(output) == y[i])
    
    acc = correct / len(y)
    return acc

def get_tflite_size(tflite_path):
    """Get model size in bytes."""
    return os.path.getsize(tflite_path)

def get_tflite_ram(tflite_path):
    """Get TF Lite tensor arena RAM usage in bytes."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    arena_size = 0
    for detail in interpreter.get_tensor_details():
        shape = detail['shape']
        if len(shape) > 0:
            dtype_size = np.dtype(detail['dtype']).itemsize
            arena_size += int(np.prod(shape)) * dtype_size
    return arena_size

def get_tflite_params(tflite_path):
    """Count parameters in TFLite model."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    total_params = 0
    for detail in interpreter.get_tensor_details():
        shape = detail['shape']
        if len(shape) > 0:
            total_params += int(np.prod(shape))
    return total_params

def quantize_model_pipeline(model, model_name, X_train, y_train, X_val, y_val, X_test, y_test):
    """Full quantization pipeline for a single model:
    float32 -> dynamic -> PTQ int8 -> (if accuracy drop>2%) QAT int8.
    Returns dict with all metrics."""
    
    results = {}
    
    # 1. Save float32 Keras model
    h5_path = os.path.join(MODELS_DIR, f"{model_name}.h5")
    model.save(h5_path)
    results['h5_size'] = os.path.getsize(h5_path)
    print(f"  {model_name} H5 size: {results['h5_size']/1024:.1f} KB")
    
    # 2. Dynamic range quantization
    dyn_path = os.path.join(MODELS_DIR, f"{model_name}_dynamic.tflite")
    convert_to_tflite_dynamic(model, dyn_path)
    results['dynamic_size'] = get_tflite_size(dyn_path)
    results['dynamic_acc'] = evaluate_tflite_accuracy(dyn_path, X_test, y_test)
    results['dynamic_ram'] = get_tflite_ram(dyn_path)
    print(f"  {model_name} Dynamic: acc={results['dynamic_acc']:.4f}, size={results['dynamic_size']/1024:.1f} KB")
    
    # 3. PTQ int8
    ptq_path = os.path.join(MODELS_DIR, f"{model_name}_int8_ptq.tflite")
    convert_to_tflite_int8_ptq(model, X_train, ptq_path)
    results['ptq_size'] = get_tflite_size(ptq_path)
    results['ptq_acc'] = evaluate_tflite_accuracy(ptq_path, X_test, y_test)
    results['ptq_ram'] = get_tflite_ram(ptq_path)
    print(f"  {model_name} PTQ int8: acc={results['ptq_acc']:.4f}, size={results['ptq_size']/1024:.1f} KB")
    
    # 4. QAT if PTQ accuracy drops >2%
    _, float32_acc = model.evaluate(X_test, y_test, verbose=0)
    results['float32_acc'] = float32_acc
    
    if float32_acc - results['ptq_acc'] > 0.02:
        print(f"  {model_name} PTQ accuracy drop >2%, applying QAT...")
        qat_path = os.path.join(MODELS_DIR, f"{model_name}_int8_qat.tflite")
        convert_to_tflite_qat(model, X_train, y_train, X_val, y_val, qat_path)
        results['qat_size'] = get_tflite_size(qat_path)
        results['qat_acc'] = evaluate_tflite_accuracy(qat_path, X_test, y_test)
        results['qat_ram'] = get_tflite_ram(qat_path)
        print(f"  {model_name} QAT int8: acc={results['qat_acc']:.4f}, size={results['qat_size']/1024:.1f} KB")
    else:
        results['qat_acc'] = None
        print(f"  {model_name} PTQ accuracy drop <=2%, skipping QAT")
    
    # 5. TFLM op compatibility
    print(f"  {model_name} TFLM op check:")
    tf.lite.experimental.Analyzer.analyze(model_content=open(ptq_path, 'rb').read())
    
    return results

def check_tflm_ops(tflite_path):
    """Check if all ops in TFLite model are supported in TFLM."""
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    # Get all ops used
    ops = interpreter._get_ops_details()
    op_names = set(op['op_name'] for op in ops)
    # Common TFLM supported ops
    tflm_ops = {'FULLY_CONNECTED', 'SOFTMAX', 'RESHAPE', 'CONV_2D', 'MAX_POOL_2D',
                'MEAN', 'RELU', 'MUL', 'ADD', 'AVERAGE_POOL_2D', 'LOGISTIC',
                'DEPTHWISE_CONV_2D', 'PAD', 'STRIDED_SLICE', 'SUB', 'PACK'}
    unsupported = op_names - tflm_ops
    return {'all_ops': list(op_names), 'unsupported': list(unsupported), 'tflm_ready': len(unsupported) == 0}

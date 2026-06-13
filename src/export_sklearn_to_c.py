import emlearn
import os
from .config import MODELS_DIR

def export_dt_to_c(dt_model, output_dir=None):
    """Export a scikit-learn Decision Tree to C code using emlearn."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(MODELS_DIR), "firmware", "include")
    os.makedirs(output_dir, exist_ok=True)

    cmodel = emlearn.convert(dt_model, method='inline')
    cmodel.save(file=os.path.join(output_dir, 'model_dt.h'), name='model_dt')
    print(f"Decision Tree exported to {output_dir}/model_dt.h")
    return cmodel

def export_rf_to_c(rf_model, output_dir=None, name='model_rf'):
    """Export a scikit-learn Random Forest to C code using emlearn."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(MODELS_DIR), "firmware", "include")
    os.makedirs(output_dir, exist_ok=True)

    cmodel = emlearn.convert(rf_model, method='inline')
    cmodel.save(file=os.path.join(output_dir, f'{name}.h'), name=name)
    print(f"Random Forest exported to {output_dir}/{name}.h")
    return cmodel

def export_tflite_to_c_header(tflite_path, output_path):
    """Convert TFLite model to C byte array header, with alignment."""
    with open(tflite_path, 'rb') as f:
        data = f.read()
    
    array_name = os.path.splitext(os.path.basename(tflite_path))[0].replace('.', '_')
    
    with open(output_path, 'w') as f:
        f.write(f'#ifndef {array_name.upper()}_H_\n')
        f.write(f'#define {array_name.upper()}_H_\n\n')
        f.write(f'#ifdef __has_attribute\n')
        f.write(f'#define ALIGNED(x) __attribute__((aligned(x)))\n')
        f.write(f'#else\n')
        f.write(f'#define ALIGNED(x)\n')
        f.write(f'#endif\n\n')
        f.write(f'ALIGNED(16) const unsigned char {array_name}[] = {{\n')
        
        for i in range(0, len(data), 12):
            chunk = data[i:i+12]
            f.write('  ' + ', '.join(f'0x{b:02x}' for b in chunk) + ',\n')
        
        f.write(f'}};\n')
        f.write(f'const unsigned int {array_name}_len = {len(data)};\n')
        f.write(f'#endif  // {array_name.upper()}_H_\n')
    
    print(f"TFLite model exported to {output_path} ({len(data)} bytes)")

def export_all(train_results):
    """Export all models to C formats."""
    output_dir = os.path.join(os.path.dirname(MODELS_DIR), "firmware", "include")
    os.makedirs(output_dir, exist_ok=True)
    
    for key in ['dt', 'rf5', 'rf20']:
        if key in train_results:
            print(f"Exporting {key} to C...")
            if key == 'dt':
                export_dt_to_c(train_results[key]['model'], output_dir)
            else:
                export_rf_to_c(train_results[key]['model'], output_dir, name=f'model_{key}')
    
    for key in ['mlp', 'cnn']:
        ptq_path = os.path.join(MODELS_DIR, f"{key}_int8_ptq.tflite")
        if os.path.exists(ptq_path):
            out_path = os.path.join(output_dir, f"model_{key}_int8.h")
            export_tflite_to_c_header(ptq_path, out_path)

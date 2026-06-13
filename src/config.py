import os
import numpy as np
import tensorflow as tf
import random

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "UCI HAR Dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Seeds
SEED = 42
SEEDS = [42, 123, 456, 789, 1024]
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

# Dataset
ACTIVITIES = ["Walking", "Walking Upstairs", "Walking Downstairs", "Sitting", "Standing", "Laying"]
N_FEATURES = 561
N_CLASSES = 6

# Training
BATCH_SIZE = 64
EPOCHS = 200
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.15
EARLY_STOPPING_PATIENCE = 30
REDUCE_LR_PATIENCE = 15
REDUCE_LR_FACTOR = 0.5
L2_REG = 1e-4

# Quantization
N_CALIBRATION_BATCHES = 200
CALIBRATION_BATCH_SIZE = 1

# Benchmark
N_WARMUP = 50
N_BENCH = 1000

# TFLM
TENSOR_ARENA_SIZE_KB = 16

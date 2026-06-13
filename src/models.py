import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Activation, Dropout, InputLayer, Reshape, Conv1D, MaxPooling1D, GlobalAveragePooling1D
from tensorflow.keras.regularizers import l2
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from .config import SEED, N_FEATURES, N_CLASSES, L2_REG

def build_dt():
    return DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=SEED)

def build_rf(n_estimators=20, max_depth=10):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=5, random_state=SEED, n_jobs=1)

def build_rf_tiny():
    return build_rf(n_estimators=5, max_depth=6)

def build_mlp():
    model = Sequential([
        InputLayer(input_shape=(N_FEATURES,)),
        Dense(64, kernel_regularizer=l2(L2_REG)),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.3),
        Dense(32, kernel_regularizer=l2(L2_REG)),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.3),
        Dense(N_CLASSES),
        BatchNormalization(),
        Activation('softmax')
    ])
    return model

def build_cnn():
    model = Sequential([
        InputLayer(input_shape=(N_FEATURES,)),
        Reshape((N_FEATURES, 1)),
        Conv1D(32, kernel_size=9, padding='valid'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling1D(pool_size=4),
        Conv1D(16, kernel_size=5, padding='valid'),
        BatchNormalization(),
        Activation('relu'),
        GlobalAveragePooling1D(),
        Dense(32, kernel_regularizer=l2(L2_REG)),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.3),
        Dense(N_CLASSES),
        BatchNormalization(),
        Activation('softmax')
    ])
    return model

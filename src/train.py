import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, cross_val_score
from .config import SEED, SEEDS, BATCH_SIZE, EPOCHS, LEARNING_RATE, VALIDATION_SPLIT, EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR, MODELS_DIR
from .models import build_dt, build_rf, build_rf_tiny, build_mlp, build_cnn
from .load_data import get_train_val_split

def train_sklearn_model(model, X_train, y_train, cv_folds=5):
    """Train sklearn model with CV. Returns model (refit on full train), cv_mean, cv_std."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    model.fit(X_train, y_train)  # refit on full training set
    return model, scores.mean(), scores.std()

def train_tf_model(build_fn, X_train, y_train, X_val, y_val, model_name, seed=SEED):
    """Train a TF/Keras model with a given seed. Saves best model. Returns history, accuracy."""
    tf.random.set_seed(seed)
    np.random.seed(seed)

    model = build_fn()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            monitor='val_accuracy'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            monitor='val_loss'
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=f"{MODELS_DIR}/{model_name}_seed{seed}.h5",
            save_best_only=True,
            monitor='val_accuracy'
        )
    ]

    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )

    _, val_acc = model.evaluate(X_val, y_val, verbose=0)
    return model, history.history, val_acc

def train_mlp_multi_seed(X_train, y_train, X_val, y_val):
    """Train MLP with 5 seeds, return list of models and accuracy stats."""
    models = []
    accs = []
    for s in SEEDS:
        print(f"Training MLP seed={s}...")
        model, history, val_acc = train_tf_model(build_mlp, X_train, y_train, X_val, y_val, "mlp", seed=s)
        models.append(model)
        accs.append(val_acc)
    return models, np.mean(accs), np.std(accs)

def train_cnn_multi_seed(X_train, y_train, X_val, y_val):
    """Train CNN with 5 seeds, return list of models and accuracy stats."""
    models = []
    accs = []
    for s in SEEDS:
        print(f"Training CNN seed={s}...")
        model, history, val_acc = train_tf_model(build_cnn, X_train, y_train, X_val, y_val, "cnn", seed=s)
        models.append(model)
        accs.append(val_acc)
    return models, np.mean(accs), np.std(accs)

def train_all_models(X_train, y_train, X_val, y_val):
    """Train all 4 models. Returns dict of results."""
    results = {}

    # Decision Tree
    print("=== Training Decision Tree ===")
    dt = build_dt()
    dt, dt_cv_mean, dt_cv_std = train_sklearn_model(dt, X_train, y_train)
    results['dt'] = {'model': dt, 'cv_mean': dt_cv_mean, 'cv_std': dt_cv_std}

    # Random Forest tiny
    print("=== Training Random Forest (5 trees) ===")
    rf5 = build_rf_tiny()
    rf5, rf5_cv_mean, rf5_cv_std = train_sklearn_model(rf5, X_train, y_train)
    results['rf5'] = {'model': rf5, 'cv_mean': rf5_cv_mean, 'cv_std': rf5_cv_std}

    # Random Forest medium
    print("=== Training Random Forest (20 trees) ===")
    rf20 = build_rf()
    rf20, rf20_cv_mean, rf20_cv_std = train_sklearn_model(rf20, X_train, y_train)
    results['rf20'] = {'model': rf20, 'cv_mean': rf20_cv_mean, 'cv_std': rf20_cv_std}

    # MLP (5 seeds)
    print("=== Training MLP (5 seeds) ===")
    mlp_models, mlp_mean, mlp_std = train_mlp_multi_seed(X_train, y_train, X_val, y_val)
    results['mlp'] = {'models': mlp_models, 'cv_mean': mlp_mean, 'cv_std': mlp_std}

    # CNN (5 seeds)
    print("=== Training CNN (5 seeds) ===")
    cnn_models, cnn_mean, cnn_std = train_cnn_multi_seed(X_train, y_train, X_val, y_val)
    results['cnn'] = {'models': cnn_models, 'cv_mean': cnn_mean, 'cv_std': cnn_std}

    return results

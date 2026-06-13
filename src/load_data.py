import numpy as np
import os
from .config import DATA_DIR, SEED


def load_uci_har(data_dir=None):
    """Load UCI HAR dataset from text files."""
    if data_dir is None:
        data_dir = DATA_DIR

    def load_txt(filename):
        with open(filename, 'r') as f:
            data = np.loadtxt(f)
        return data

    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    X_train = load_txt(os.path.join(train_dir, "X_train.txt"))
    y_train = load_txt(os.path.join(train_dir, "y_train.txt")).astype(int) - 1
    subject_train = load_txt(os.path.join(train_dir, "subject_train.txt")).astype(int)

    X_test = load_txt(os.path.join(test_dir, "X_test.txt"))
    y_test = load_txt(os.path.join(test_dir, "y_test.txt")).astype(int) - 1
    subject_test = load_txt(os.path.join(test_dir, "subject_test.txt")).astype(int)

    assert X_train.shape == (7352, 561), f"Expected (7352,561), got {X_train.shape}"
    assert X_test.shape == (2947, 561), f"Expected (2947,561), got {X_test.shape}"
    assert y_train.min() == 0 and y_train.max() == 5
    assert y_test.min() == 0 and y_test.max() == 5

    print(f"Loaded UCI HAR Dataset:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test:  {X_test.shape},  y_test:  {y_test.shape}")
    print(f"  X_train range: [{X_train.min():.3f}, {X_train.max():.3f}]")

    return X_train, X_test, y_train, y_test, subject_train, subject_test


def get_train_val_split(X_train, y_train, val_split=0.15, seed=SEED):
    """Split training data into train/val preserving class distribution."""
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=val_split,
        stratify=y_train, random_state=seed
    )
    return X_tr, X_val, y_tr, y_val

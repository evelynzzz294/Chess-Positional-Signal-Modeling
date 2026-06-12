"""
Train a CNN classifier for chess positional feature datasets.

Select a feature and side in the configuration section, then run the script on a
balanced NPZ dataset produced by prepare_fen_tensor_dataset.py. The trainer can
load signed integer board tensors with shape (N, 8, 8) or one-hot tensors with
shape (N, 8, 8, 12). Integer tensors are converted automatically to the 12-channel
one-hot representation used by the CNN.

Supported features:
    0  double_pawns
    1  pawn_islands
    2  bad_bishops
    3  rook_open_file
    4  outpost_pieces
    5  king_safety
    6  connected_rooks
    7  piece_mobility
    8  space_advantage

Default dataset path:
    data/npz/{feature_name}_{side}_balanced.npz

Main outputs:
    trained Keras model
    training report
    accuracy/loss plots
    confusion matrix
    classification report
    optional ZIP package of results

Requirements:
    numpy, tensorflow, scikit-learn, matplotlib
"""

from __future__ import annotations

from pathlib import Path

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

# Choose one feature ID:
#   0 double_pawns
#   1 pawn_islands
#   2 bad_bishops
#   3 rook_open_file
#   4 outpost_pieces
#   5 king_safety
#   6 connected_rooks
#   7 piece_mobility
#   8 space_advantage
SELECTED_FEATURE_ID = 4

# Choose one side: "white" or "black"
FEATURE_SIDE = "white"

# Repository-relative default paths. These defaults work whether the file is kept
# in the repository root or moved into a scripts/ directory.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
DATASET_DIR = PROJECT_ROOT / "data" / "npz"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

# Leave empty to use data/npz/{feature_name}_{side}_balanced.npz.
# Or set a custom NPZ path manually.
CUSTOM_NPZ_FILE_PATH = ""

# Set True to print the feature table and exit.
LIST_FEATURES_AND_EXIT = False

# Result packaging. Automatic browser download only works in Google Colab.
CREATE_RESULTS_ZIP = True
DOWNLOAD_RESULTS_ZIP_TO_LAPTOP = False
INCLUDE_BEST_CHECKPOINT_IN_ZIP = True
INCLUDE_MISCLASSIFIED_FENS_IN_ZIP = True


# =============================================================================
# 2. FEATURE CONFIGURATION TABLE
# =============================================================================

FEATURE_CONFIGS = {
    0: {
        "name": "double_pawns",
        "display": "Doubled Pawn Count Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} has no doubled pawn files",
            1: "{Side} has one doubled pawn file",
            2: "{Side} has two or more doubled pawn files",
        },
        "weights": {0: 1.0, 1: 1.0, 2: 1.5},
        "description": "Counts files where the selected side has two or more pawns.",
    },
    1: {
        "name": "pawn_islands",
        "display": "Pawn Island Count Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} has one pawn island",
            1: "{Side} has two pawn islands",
            2: "{Side} has three or more pawn islands",
        },
        "weights": {0: 1.0, 1: 1.2, 2: 2.0, 3: 4.0},
        "description": "Counts separated groups of pawns for the selected side.",
    },
    2: {
        "name": "bad_bishops",
        "display": "Bad Bishop Count Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} has no bad bishops",
            1: "{Side} has one bad bishop",
            2: "{Side} has two bad bishops",
        },
        "weights": {0: 1.0, 1: 1.5, 2: 4.0},
        "description": "Counts how many bishops of the selected side are restricted by own pawns.",
    },
    3: {
        "name": "rook_open_file",
        "display": "Rooks on Open Files Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} has no rooks on open files",
            1: "{Side} has one rook on an open file",
            2: "{Side} has two rooks on open files",
        },
        "weights": {0: 1.0, 1: 1.0, 2: 1.0},
        "description": "Counts rooks of the selected side placed on open files.",
    },
    4: {
        "name": "outpost_pieces",
        "display": "Outpost Piece Count Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} has no outpost pieces",
            1: "{Side} has one outpost piece",
            2: "{Side} has two or more outpost pieces",
        },
        "weights": {0: 1.0, 1: 1.8, 2: 4.0},
        "description": "Counts pieces of the selected side placed on strong outpost squares.",
    },
    5: {
        "name": "king_safety",
        "display": "King Safety Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} king is relatively safe",
            1: "{Side} king safety is moderate or unclear",
            2: "{Side} king is unsafe",
        },
        "weights": {0: 1.0, 1: 1.2, 2: 2.0},
        "description": "Classifies safety of the selected side's king.",
    },
    6: {
        "name": "connected_rooks",
        "display": "Connected Rooks Classification",
        "num_classes": 2,
        "labels": {
            0: "{Side} rooks are not connected",
            1: "{Side} rooks are connected",
        },
        "weights": {0: 1.0, 1: 1.5},
        "description": "Detects whether the selected side's rooks are connected.",
    },
    7: {
        "name": "piece_mobility",
        "display": "Piece Mobility Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} has low piece mobility",
            1: "{Side} has medium piece mobility",
            2: "{Side} has high piece mobility",
        },
        "weights": {0: 1.3, 1: 1.0, 2: 1.3},
        "description": "Classifies total piece mobility for the selected side.",
    },
    8: {
        "name": "space_advantage",
        "display": "Space Advantage Classification",
        "num_classes": 3,
        "labels": {
            0: "{Side} has little or no space advantage",
            1: "{Side} has moderate space advantage",
            2: "{Side} has strong space advantage",
        },
        "weights": {0: 1.0, 1: 1.1, 2: 1.5},
        "description": "Classifies space advantage for the selected side.",
    },
}


# =============================================================================
# 3. TRAINING CONFIGURATION
# =============================================================================

EPOCHS = 30
BATCH_SIZE = 36
LEARNING_RATE = 0.0003
EARLY_STOPPING_PATIENCE = 5
VALIDATION_SPLIT = 0.20
RANDOM_SEED = 42
SPLIT_RANDOM_STATE = 111

# Class weights. Use either automatic or feature-specific custom weights.
USE_AUTO_CLASS_WEIGHTS = False

# Training-only augmentation.
USE_DATA_AUGMENTATION = True
AUGMENTATION_FACTOR = 2
MINORITY_AUGMENTATION_THRESHOLD = 0.70
CAP_AUGMENTED_CLASS_TO_MAJORITY = True

# Symbolic chess tensor augmentation. Horizontal mirror is usually safe.
# Vertical flip is disabled because pawn direction and side semantics may change.
AUGMENT_HORIZONTAL_MIRROR = True
AUGMENT_VERTICAL_FLIP = False
AUGMENT_RANDOM_NOISE = False
NOISE_STD = 0.01

EXPECTED_SHAPE = (8, 8, 12)
EXPECTED_SAMPLES_RANGE = (1, 10_000_000)

# Integer board tensor encoding.
#   "auto"                 : detect encoding from values. Recommended.
#   "zero_to_12"           : 0 empty, 1..6 black p/r/n/b/q/k, 7..12 white P/R/N/B/Q/K.
#   "signed"               : 0 empty, negative black pieces, positive white pieces, using chess piece types
#                              pawn=1, knight=2, bishop=3, rook=4, queen=5, king=6.
#   "selected_side_positive": 0 empty, positive piece IDs 1..6 belong to FEATURE_SIDE.
#
# This matters for black feature datasets: many generated black-only tensors use -1 for black pawns.
# Negative values are supported so black-side datasets are preserved correctly.
INTEGER_BOARD_ENCODING = "auto"
VERIFY_SAVED_MODEL_LOAD = True


# =============================================================================
# 4. IMPORTS
# =============================================================================

import os
import zipfile
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight, shuffle
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.initializers import he_normal
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling2D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

try:
    import seaborn as sns
except ImportError:
    sns = None


# =============================================================================
# 5. DERIVED CONFIGURATION
# =============================================================================

def list_available_features() -> None:
    print("\nAvailable features")
    print("-" * 80)
    print(f"{'ID':<5} {'Feature':<25} {'Classes':<8} Task")
    print("-" * 80)
    for feature_id, cfg in FEATURE_CONFIGS.items():
        print(f"{feature_id:<5} {cfg['name']:<25} {cfg['num_classes']:<8} {cfg['display']}")
    print("-" * 80)
    print('FEATURE_SIDE must be "white" or "black".\n')


def get_active_config() -> dict:
    side = FEATURE_SIDE.lower().strip()
    if side not in {"white", "black"}:
        raise ValueError(f'FEATURE_SIDE must be "white" or "black", got {FEATURE_SIDE!r}')

    if SELECTED_FEATURE_ID not in FEATURE_CONFIGS:
        list_available_features()
        raise ValueError(f"Unknown SELECTED_FEATURE_ID={SELECTED_FEATURE_ID}")

    cfg = FEATURE_CONFIGS[SELECTED_FEATURE_ID].copy()
    side_display = "White" if side == "white" else "Black"
    dataset_name = f"{cfg['name']}_{side}"
    npz_path = CUSTOM_NPZ_FILE_PATH.strip() or str(DATASET_DIR / f"{dataset_name}_balanced.npz")

    class_labels = {
        int(k): str(v).format(Side=side_display, side=side)
        for k, v in cfg["labels"].items()
    }

    return {
        **cfg,
        "side": side,
        "side_display": side_display,
        "dataset_name": dataset_name,
        "feature_type": f"{side_display} {cfg['display']}",
        "npz_path": npz_path,
        "class_labels": class_labels,
        "expected_classes": list(range(int(cfg["num_classes"]))),
        "output_dir": str(OUTPUT_ROOT / "reports" / f"chess_cnn_results_{dataset_name}"),
        "model_path": str(OUTPUT_ROOT / "models" / f"{dataset_name}_classifier_model.keras"),
        "checkpoint_dir": str(OUTPUT_ROOT / "checkpoints" / f"checkpoints_{dataset_name}"),
    }


ACTIVE_CONFIG = get_active_config()

DATASET_NAME = ACTIVE_CONFIG["dataset_name"]
FEATURE_TYPE = ACTIVE_CONFIG["feature_type"]
NPZ_FILE_PATH = ACTIVE_CONFIG["npz_path"]
CLASS_LABELS = ACTIVE_CONFIG["class_labels"]
NUM_CLASSES = int(ACTIVE_CONFIG["num_classes"])
EXPECTED_CLASSES = ACTIVE_CONFIG["expected_classes"]
CUSTOM_CLASS_WEIGHTS = ACTIVE_CONFIG["weights"]
OUTPUT_DIR = ACTIVE_CONFIG["output_dir"]
MODEL_SAVE_PATH = ACTIVE_CONFIG["model_path"]
CHECKPOINT_DIR = ACTIVE_CONFIG["checkpoint_dir"]


# =============================================================================
# 6. BASIC UTILITIES
# =============================================================================

def set_random_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_output_dirs() -> None:
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def file_size_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024) if os.path.exists(path) else 0.0


def print_run_header() -> None:
    list_available_features()
    print("=" * 80)
    print(f"CHESS CNN CLASSIFIER - {DATASET_NAME.upper()}")
    print(f"Feature type: {FEATURE_TYPE}")
    print("=" * 80)
    print("\nActive selection:")
    print(f"  SELECTED_FEATURE_ID = {SELECTED_FEATURE_ID}")
    print(f"  FEATURE_SIDE        = {FEATURE_SIDE}")
    print(f"  Dataset name        = {DATASET_NAME}")
    print(f"  Dataset path        = {NPZ_FILE_PATH}")
    print(f"  Description         = {ACTIVE_CONFIG['description']}")
    print(f"\nClasses ({NUM_CLASSES}):")
    for cls, label in CLASS_LABELS.items():
        print(f"  {cls}: {label}")
    print("\nTraining configuration:")
    print(f"  Epochs:              {EPOCHS}")
    print(f"  Batch size:          {BATCH_SIZE}")
    print(f"  Learning rate:       {LEARNING_RATE}")
    print(f"  Validation split:    {VALIDATION_SPLIT}")
    print(f"  Data augmentation:   {USE_DATA_AUGMENTATION} (training only)")
    print(f"  Class weights:       {CUSTOM_CLASS_WEIGHTS if not USE_AUTO_CLASS_WEIGHTS else 'auto-computed'}")
    print(f"  Output directory:    {OUTPUT_DIR}")
    print(f"  Model save path:     {MODEL_SAVE_PATH}")
    print("=" * 80 + "\n")


# =============================================================================
# 7. DATA LOADING AND VALIDATION
# =============================================================================

def get_array_by_possible_keys(data, possible_keys, fallback_index: int, array_name: str):
    keys = list(data.keys())
    for key in possible_keys:
        if key in keys:
            return data[key], key
    if len(keys) > fallback_index:
        fallback_key = keys[fallback_index]
        print(f"Warning: using fallback key {fallback_key!r} for {array_name}")
        return data[fallback_key], fallback_key
    raise ValueError(f"Could not find {array_name}. Available keys: {keys}")


def _detect_integer_board_encoding(board_int: np.ndarray) -> str:
    """
    Detect the encoding used by an integer board tensor.

    Supported encodings:
      zero_to_12:
        0 empty; 1..6 black p/r/n/b/q/k; 7..12 white P/R/N/B/Q/K.
      signed:
        0 empty; negative black pieces, positive white pieces;
        abs(value): pawn=1, knight=2, bishop=3, rook=4, queen=5, king=6.
      selected_side_positive:
        0 empty; positive values 1..6 are pieces of FEATURE_SIDE only.

    Why this exists:
      Black-only feature datasets often store black pawns as -1, so signed
      encoding support is required to preserve black pieces.
    """
    if INTEGER_BOARD_ENCODING != "auto":
        allowed = {"zero_to_12", "signed", "selected_side_positive"}
        if INTEGER_BOARD_ENCODING not in allowed:
            raise ValueError(
                f"INTEGER_BOARD_ENCODING must be 'auto' or one of {sorted(allowed)}, "
                f"got {INTEGER_BOARD_ENCODING!r}"
            )
        return INTEGER_BOARD_ENCODING

    unique_values = sorted(set(np.unique(board_int).tolist()) - {0})
    if not unique_values:
        return "empty"

    if any(v < 0 for v in unique_values):
        return "signed"

    if any(v > 12 for v in unique_values):
        raise ValueError(f"Unknown integer board encoding. Values found: {unique_values}")

    if any(v > 6 for v in unique_values):
        return "zero_to_12"

    # Ambiguous case: only positive 1..6 values.
    # For one-sided feature datasets, treat them as selected-side pieces.
    # Example: white pawn-only tensors often use +1 for white pawns.
    return "selected_side_positive"


def convert_to_12_channels(board_tensor: np.ndarray) -> np.ndarray:
    """
    Convert integer board tensor (N,8,8) to one-hot tensor (N,8,8,12).

    Output channel order:
      0 black pawn, 1 black rook, 2 black knight, 3 black bishop, 4 black queen, 5 black king,
      6 white pawn, 7 white rook, 8 white knight, 9 white bishop, 10 white queen, 11 white king.

    Supports both 0..12 encoding and signed chess-piece encoding.
    """
    if board_tensor.ndim != 3 or board_tensor.shape[1:] != (8, 8):
        raise ValueError(f"Expected shape (N,8,8), got {board_tensor.shape}")

    board_int = board_tensor.astype(np.int32)
    output = np.zeros((board_int.shape[0], 8, 8, 12), dtype=np.float32)

    encoding = _detect_integer_board_encoding(board_int)
    unique_values = sorted(set(np.unique(board_int).tolist()))
    print(f"Detected integer board encoding: {encoding}")
    print(f"Integer board values: {unique_values}")

    if encoding == "empty":
        print("Warning: integer board tensor contains only empty squares.")
        return output

    if encoding == "zero_to_12":
        # 1..12 already maps directly to channels 0..11.
        for piece_id in range(1, 13):
            output[..., piece_id - 1] = board_int == piece_id
        valid_values = set(range(13))

    elif encoding == "signed":
        # signed encoding uses standard chess piece type numbers:
        # pawn=1, knight=2, bishop=3, rook=4, queen=5, king=6.
        signed_to_channel = {
            -1: 0,  # black pawn
            -4: 1,  # black rook
            -2: 2,  # black knight
            -3: 3,  # black bishop
            -5: 4,  # black queen
            -6: 5,  # black king
             1: 6,  # white pawn
             4: 7,  # white rook
             2: 8,  # white knight
             3: 9,  # white bishop
             5: 10, # white queen
             6: 11, # white king
        }
        for piece_value, channel in signed_to_channel.items():
            output[..., channel] = board_int == piece_value
        valid_values = set(signed_to_channel.keys()) | {0}

    elif encoding == "selected_side_positive":
        # Ambiguous positive-only 1..6 tensors are interpreted as pieces of FEATURE_SIDE.
        # This is useful for one-sided datasets such as white_double_pawns where +1 means selected-side pawn.
        if FEATURE_SIDE.lower().strip() == "black":
            selected_side_to_channel = {
                1: 0,  # black pawn
                4: 1,  # black rook
                2: 2,  # black knight
                3: 3,  # black bishop
                5: 4,  # black queen
                6: 5,  # black king
            }
        else:
            selected_side_to_channel = {
                1: 6,  # white pawn
                4: 7,  # white rook
                2: 8,  # white knight
                3: 9,  # white bishop
                5: 10, # white queen
                6: 11, # white king
            }
        for piece_value, channel in selected_side_to_channel.items():
            output[..., channel] = board_int == piece_value
        valid_values = set(selected_side_to_channel.keys()) | {0}

    else:
        raise ValueError(f"Unsupported integer board encoding: {encoding}")

    unknown = sorted(set(unique_values) - valid_values)
    if unknown:
        print(f"Warning: unknown piece IDs ignored: {unknown}")

    original_nonzero = int(np.count_nonzero(board_int))
    converted_nonzero = int(np.count_nonzero(output))
    print(f"Integer non-empty squares: {original_nonzero}")
    print(f"Converted one-hot non-empty squares: {converted_nonzero}")

    if original_nonzero > 0 and converted_nonzero == 0:
        raise ValueError(
            "Integer board conversion produced all-zero one-hot tensors even though input had pieces. "
            "Check INTEGER_BOARD_ENCODING and FEATURE_SIDE."
        )

    return output

def load_npz_data(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    print(f"Loading data from {file_path}...")
    data = np.load(file_path)
    print(f"Available NPZ keys: {list(data.keys())}")

    X, x_key = get_array_by_possible_keys(
        data,
        possible_keys=("boards", "X", "positions", "tensors"),
        fallback_index=0,
        array_name="board data",
    )
    Y, y_key = get_array_by_possible_keys(
        data,
        possible_keys=("labels", "y", "targets"),
        fallback_index=1,
        array_name="labels",
    )

    print(f"Using board key: {x_key}")
    print(f"Using label key: {y_key}")

    X = X.astype(np.float32)
    Y = np.asarray(Y).astype(np.int32).reshape(-1)

    if len(X) != len(Y):
        raise ValueError(f"X/Y length mismatch: len(X)={len(X)}, len(Y)={len(Y)}")

    print(f"Original X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")

    if X.ndim == 3:
        print("Converting integer board tensor to 12-channel one-hot tensor...")
        print(f"Unique board values: {np.unique(X)}")
        X = convert_to_12_channels(X)
    elif X.ndim == 4:
        if X.shape[1:] != EXPECTED_SHAPE:
            raise ValueError(f"Expected X shape (N,8,8,12), got {X.shape}")
    else:
        raise ValueError(f"Expected X rank 3 or 4, got rank {X.ndim}")

    print(f"Final X shape: {X.shape}")
    print(f"Unique labels: {np.unique(Y)}")
    print(f"Label distribution: {dict(zip(*np.unique(Y, return_counts=True)))}")
    return X, Y


def validate_dataset(X: np.ndarray, Y: np.ndarray) -> bool:
    print("\n" + "=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)
    ok = True

    if not (EXPECTED_SAMPLES_RANGE[0] <= len(X) <= EXPECTED_SAMPLES_RANGE[1]):
        print(f"Warning: sample count {len(X)} outside expected range {EXPECTED_SAMPLES_RANGE}")
        ok = False
    else:
        print(f"✓ Sample count: {len(X)}")

    if X.shape[1:] != EXPECTED_SHAPE:
        print(f"Warning: tensor shape {X.shape[1:]} does not match expected {EXPECTED_SHAPE}")
        ok = False
    else:
        print(f"✓ Tensor shape: {X.shape[1:]}")

    actual_classes = sorted(np.unique(Y).tolist())
    if actual_classes != EXPECTED_CLASSES:
        print(f"Warning: found classes {actual_classes}, expected {EXPECTED_CLASSES}")
        print("Update FEATURE_CONFIGS if your dataset uses different labels/classes.")
        ok = False
    else:
        print(f"✓ Classes: {actual_classes}")

    print("\nConfigured labels and counts:")
    for cls, label in CLASS_LABELS.items():
        print(f"  {cls}: {label} -> {int(np.sum(Y == cls))} samples")

    print("=" * 60)
    print("✅ Validation passed.\n" if ok else "⚠️ Validation warnings found. Verify dataset/config.\n")
    return ok


def ensure_dataset_file_exists(file_path: str) -> None:
    print(f"\nChecking dataset file: {file_path}")
    if os.path.exists(file_path):
        print("File exists: True")
        return

    print("File exists: False")
    print("\nERROR: Dataset file not found.")
    print(f"Expected: {file_path}")
    print("\nFix options:")
    print(f"  1. Put the dataset in data/npz/")
    print("  2. Set CUSTOM_NPZ_FILE_PATH to the actual file path")

    if DATASET_DIR.exists():
        print(f"Available files in {DATASET_DIR}:")
        for child in sorted(DATASET_DIR.iterdir()):
            print(f"  {child.name}")
    raise FileNotFoundError(file_path)


# =============================================================================
# 8. TRAINING-ONLY DATA AUGMENTATION
# =============================================================================

def augment_board(board: np.ndarray) -> np.ndarray:
    augmented = board.copy()

    if AUGMENT_HORIZONTAL_MIRROR and np.random.random() > 0.5:
        augmented = np.flip(augmented, axis=1)

    if AUGMENT_VERTICAL_FLIP and np.random.random() > 0.5:
        augmented = np.flip(augmented, axis=0)

    if AUGMENT_RANDOM_NOISE and np.random.random() > 0.5:
        noise = np.random.normal(0, NOISE_STD, augmented.shape)
        augmented = np.clip(augmented + noise, 0, 1)

    return augmented.astype(np.float32)


def augment_minority_classes(X_train: np.ndarray, Y_train: np.ndarray):
    print("\n" + "=" * 80)
    print("APPLYING TRAINING-ONLY DATA AUGMENTATION")
    print("=" * 80)

    classes, counts = np.unique(Y_train, return_counts=True)
    count_by_class = {int(c): int(n) for c, n in zip(classes, counts)}
    max_count = max(count_by_class.values())

    print("Original training distribution:")
    for c in classes:
        print(f"  Class {int(c)}: {count_by_class[int(c)]}")

    X_parts = [X_train]
    Y_parts = [Y_train]

    for cls in classes:
        cls = int(cls)
        cls_count = count_by_class[cls]
        if cls_count >= max_count * MINORITY_AUGMENTATION_THRESHOLD:
            continue

        cls_indices = np.where(Y_train == cls)[0]
        requested = int(cls_count * AUGMENTATION_FACTOR)
        if CAP_AUGMENTED_CLASS_TO_MAJORITY:
            requested = min(requested, max_count - cls_count)

        if requested <= 0:
            continue

        print(f"  Augmenting class {cls}: adding {requested} samples")
        sampled = np.random.choice(cls_indices, size=requested, replace=True)
        X_new = np.stack([augment_board(X_train[i]) for i in sampled], axis=0)
        Y_new = np.full(requested, cls, dtype=np.int32)
        X_parts.append(X_new)
        Y_parts.append(Y_new)

    X_aug = np.concatenate(X_parts, axis=0)
    Y_aug = np.concatenate(Y_parts, axis=0)
    X_aug, Y_aug = shuffle(X_aug, Y_aug, random_state=RANDOM_SEED)

    print("Augmented training distribution:")
    for c, n in zip(*np.unique(Y_aug, return_counts=True)):
        print(f"  Class {int(c)}: {int(n)}")
    print(f"Training samples: {len(X_train)} -> {len(X_aug)}")
    print("=" * 80 + "\n")
    return X_aug, Y_aug


# =============================================================================
# 9. MODEL
# =============================================================================

def create_conv_network(input_shape: tuple[int, int, int]) -> Model:
    inputs = Input(shape=input_shape)

    x = Conv2D(128, (3, 3), padding="same", kernel_initializer=he_normal())(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(128, (7, 7), padding="same", kernel_initializer=he_normal())(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = MaxPooling2D((2, 2))(x)

    x = Conv2D(256, (3, 3), padding="same", kernel_initializer=he_normal())(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(256, (7, 7), padding="same", kernel_initializer=he_normal())(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Flatten()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    return Model(inputs, x, name="conv_feature_extractor")


def build_model(input_shape: tuple[int, int, int], num_classes: int) -> Model:
    board_input = Input(shape=input_shape, name="board_input")
    features = create_conv_network(input_shape)(board_input)
    x = Dense(128, activation="relu")(features)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    model = Model(board_input, output, name=f"{DATASET_NAME}_classifier")
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# =============================================================================
# 10. FEN ERROR LOGGING
# =============================================================================

def tensor_to_fen(tensor: np.ndarray) -> str:
    index_to_piece = {
        0: "p", 1: "r", 2: "n", 3: "b", 4: "q", 5: "k",
        6: "P", 7: "R", 8: "N", 9: "B", 10: "Q", 11: "K",
    }

    rows = []
    for row in range(8):
        fen_row = []
        empty = 0
        for col in range(8):
            piece_indices = np.where(tensor[row, col, :] > 0.5)[0]
            if len(piece_indices):
                if empty:
                    fen_row.append(str(empty))
                    empty = 0
                fen_row.append(index_to_piece[int(piece_indices[0])])
            else:
                empty += 1
        if empty:
            fen_row.append(str(empty))
        rows.append("".join(fen_row))
    return "/".join(rows) + " w KQkq - 0 1"


class DetailedMetricsCallback(tf.keras.callbacks.Callback):
    def __init__(self, X_val: np.ndarray, Y_val: np.ndarray):
        super().__init__()
        self.X_val = X_val
        self.Y_val = Y_val
        self.epoch_metrics = []

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.X_val, verbose=0)
        pred_cls = np.argmax(pred, axis=1)

        per_class_acc = {}
        for cls in np.unique(self.Y_val):
            mask = self.Y_val == cls
            per_class_acc[int(cls)] = float(np.mean(pred_cls[mask] == self.Y_val[mask])) if np.sum(mask) else 0.0

        self.epoch_metrics.append({"epoch": epoch + 1, "per_class_accuracy": per_class_acc})
        print("\n  Per-class validation accuracy:")
        for cls, acc in per_class_acc.items():
            print(f"    Class {cls}: {acc:.4f}")


class MisclassificationCallback(tf.keras.callbacks.Callback):
    def __init__(self, X_val: np.ndarray, Y_val: np.ndarray, output_dir: str, start_epoch: int = 5):
        super().__init__()
        self.X_val = X_val
        self.Y_val = Y_val
        self.output_dir = output_dir
        self.start_epoch = start_epoch
        os.makedirs(output_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        if epoch + 1 < self.start_epoch:
            return
        print("\n  Capturing misclassified FENs...")
        pred = self.model.predict(self.X_val, verbose=0)
        pred_cls = np.argmax(pred, axis=1)

        errors = defaultdict(list)
        for i in range(len(self.X_val)):
            if pred_cls[i] != self.Y_val[i]:
                true_label = int(self.Y_val[i])
                errors[true_label].append(
                    f"{tensor_to_fen(self.X_val[i])},predicted:{int(pred_cls[i])},confidence:{float(np.max(pred[i])):.4f}"
                )

        total = 0
        for label, rows in errors.items():
            path = os.path.join(self.output_dir, f"label_{label}_epoch_{epoch + 1}.txt")
            with open(path, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(row + "\n")
            total += len(rows)
            print(f"    Label {label}: {len(rows)} misclassified")
        print(f"    Total misclassified: {total}/{len(self.X_val)}")


# =============================================================================
# 11. TRAINING HELPERS
# =============================================================================

def get_class_weights(Y_train: np.ndarray) -> dict[int, float]:
    classes = np.unique(Y_train)

    if USE_AUTO_CLASS_WEIGHTS:
        arr = class_weight.compute_class_weight(class_weight="balanced", classes=classes, y=Y_train)
        weights = {int(c): float(w) for c, w in zip(classes, arr)}
        print(f"Using auto-computed class weights: {weights}")
        return weights

    weights = {int(c): float(CUSTOM_CLASS_WEIGHTS.get(int(c), 1.0)) for c in classes}
    missing = [int(c) for c in classes if int(c) not in CUSTOM_CLASS_WEIGHTS]
    if missing:
        print(f"Warning: missing custom weights for classes {missing}; using 1.0")
    print(f"Using feature-specific custom class weights: {weights}")
    return weights


def create_callbacks(X_val: np.ndarray, Y_val: np.ndarray):
    checkpoint = ModelCheckpoint(
        filepath=os.path.join(CHECKPOINT_DIR, "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )
    detailed = DetailedMetricsCallback(X_val, Y_val)
    miscls = MisclassificationCallback(
        X_val,
        Y_val,
        output_dir=os.path.join(OUTPUT_DIR, "misclassified_fens"),
        start_epoch=5,
    )
    return [checkpoint, early_stop, detailed, miscls], detailed


# =============================================================================
# 12. EVALUATION / SAVE OUTPUTS
# =============================================================================

def evaluate_model(model: Model, X_val: np.ndarray, Y_val: np.ndarray):
    print("=" * 80)
    print("FINAL MODEL EVALUATION")
    print("=" * 80)

    pred = model.predict(X_val, verbose=0)
    pred_cls = np.argmax(pred, axis=1)

    print("\nTrue validation distribution:")
    print({int(k): int(v) for k, v in zip(*np.unique(Y_val, return_counts=True))})
    print("Prediction distribution:")
    print({int(k): int(v) for k, v in zip(*np.unique(pred_cls, return_counts=True))})

    labels = list(range(NUM_CLASSES))
    target_names = [CLASS_LABELS.get(i, f"Class {i}") for i in labels]

    report = classification_report(
        Y_val,
        pred_cls,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )
    cm = confusion_matrix(Y_val, pred_cls, labels=labels)

    print("Classification Report:")
    print(report)
    print("\nConfusion Matrix:")
    print(cm)
    return pred, pred_cls, cm, report


def create_visualizations(history, detailed_metrics, Y_train, Y_val, pred, cm) -> tuple[str, str]:
    print("Creating visualizations...")

    # Accuracy plot
    plt.figure(figsize=(10, 6))
    plt.plot(history.history["accuracy"], label="Train Accuracy", marker="o")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy", marker="s")
    plt.title(f"Accuracy - {DATASET_NAME}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim([0, 1.05])
    accuracy_path = os.path.join(OUTPUT_DIR, "accuracy_plot.png")
    plt.tight_layout()
    plt.savefig(accuracy_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Comprehensive figure
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(history.history["accuracy"], label="Train", marker="o")
    ax1.plot(history.history["val_accuracy"], label="Val", marker="s")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(history.history["loss"], label="Train", marker="o")
    ax2.plot(history.history["val_loss"], label="Val", marker="s")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(gs[0, 2])
    if sns is not None:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax3)
    else:
        ax3.imshow(cm)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax3.text(j, i, str(int(cm[i, j])), ha="center", va="center")
    ax3.set_title("Confusion Matrix")
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("True")

    ax4 = fig.add_subplot(gs[1, 0])
    unique, counts = np.unique(Y_train, return_counts=True)
    ax4.bar(unique, counts, edgecolor="black")
    ax4.set_title("Training Class Distribution")
    ax4.set_xlabel("Class")
    ax4.set_ylabel("Samples")
    ax4.grid(True, axis="y", alpha=0.3)

    ax5 = fig.add_subplot(gs[1, 1])
    for cls in np.unique(Y_val):
        vals = [m["per_class_accuracy"].get(int(cls), 0.0) for m in detailed_metrics.epoch_metrics]
        ax5.plot(range(1, len(vals) + 1), vals, marker="o", label=f"Class {int(cls)}")
    ax5.set_title("Per-Class Validation Accuracy")
    ax5.set_xlabel("Epoch")
    ax5.set_ylabel("Accuracy")
    ax5.set_ylim([0, 1.05])
    ax5.grid(True, alpha=0.3)
    ax5.legend()

    ax6 = fig.add_subplot(gs[1, 2])
    confidences = np.max(pred, axis=1)
    ax6.hist(confidences, bins=50, edgecolor="black", alpha=0.7)
    ax6.axvline(np.mean(confidences), linestyle="--", label=f"Mean {np.mean(confidences):.3f}")
    ax6.set_title("Prediction Confidence")
    ax6.set_xlabel("Confidence")
    ax6.set_ylabel("Frequency")
    ax6.grid(True, axis="y", alpha=0.3)
    ax6.legend()

    fig.suptitle(f"Chess CNN Classifier - {DATASET_NAME}", fontsize=16, fontweight="bold")
    viz_path = os.path.join(OUTPUT_DIR, "comprehensive_training_analysis.png")
    plt.savefig(viz_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"✓ Accuracy plot saved to {accuracy_path}")
    print(f"✓ Comprehensive visualization saved to {viz_path}")
    return viz_path, accuracy_path


def save_models(model: Model) -> dict:
    print("\n" + "=" * 80)
    print("SAVING MODELS")
    print("=" * 80)

    full_path = MODEL_SAVE_PATH
    model.save(full_path)
    full_size = file_size_mb(full_path)
    print(f"Full model: {full_path} ({full_size:.2f} MB)")

    inference_path = full_path.replace(".keras", "_inference.keras")
    model.save(inference_path, include_optimizer=False)
    inference_size = file_size_mb(inference_path)
    print(f"Inference model: {inference_path} ({inference_size:.2f} MB)")

    weights_path = full_path.replace(".keras", ".weights.h5")
    model.save_weights(weights_path)
    weights_size = file_size_mb(weights_path)
    print(f"Weights only: {weights_path} ({weights_size:.2f} MB)")

    tflite_path = full_path.replace(".keras", ".tflite")
    tflite_size = None
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        tflite_size = file_size_mb(tflite_path)
        print(f"TFLite model: {tflite_path} ({tflite_size:.2f} MB)")
    except Exception as exc:
        print(f"TFLite conversion failed: {exc}")

    return {
        "full_path": full_path,
        "inference_path": inference_path,
        "weights_path": weights_path,
        "tflite_path": tflite_path,
        "full_size": full_size,
        "inference_size": inference_size,
        "weights_size": weights_size,
        "tflite_size": tflite_size,
    }


def save_training_history(history) -> str:
    path = os.path.join(OUTPUT_DIR, "training_history.npz")
    np.savez(
        path,
        accuracy=history.history["accuracy"],
        val_accuracy=history.history["val_accuracy"],
        loss=history.history["loss"],
        val_loss=history.history["val_loss"],
    )
    print(f"✓ Training history saved to {path}")
    return path


def save_training_report(history, X_train, X_val, Y_train, Y_val, class_weights, report, cm, model_info) -> str:
    path = os.path.join(OUTPUT_DIR, "training_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"CHESS CNN CLASSIFIER - {DATASET_NAME}\n")
        f.write(f"Feature type: {FEATURE_TYPE}\n")
        f.write("=" * 80 + "\n\n")
        f.write("Selection:\n")
        f.write(f"  SELECTED_FEATURE_ID: {SELECTED_FEATURE_ID}\n")
        f.write(f"  FEATURE_SIDE: {FEATURE_SIDE}\n")
        f.write(f"  Dataset file: {NPZ_FILE_PATH}\n\n")
        f.write("Class labels:\n")
        for cls, label in CLASS_LABELS.items():
            f.write(f"  {cls}: {label}\n")
        f.write("\nTraining configuration:\n")
        f.write(f"  Epochs max: {EPOCHS}\n")
        f.write(f"  Epochs run: {len(history.history['loss'])}\n")
        f.write(f"  Batch size: {BATCH_SIZE}\n")
        f.write(f"  Learning rate: {LEARNING_RATE}\n")
        f.write(f"  Data augmentation: {USE_DATA_AUGMENTATION}\n")
        f.write("  Augmentation applied to: training set only\n")
        f.write(f"  Class weights: {class_weights}\n")
        f.write(f"  Training samples: {len(X_train)}\n")
        f.write(f"  Validation samples: {len(X_val)}\n")
        f.write(f"  Training label distribution: {dict(zip(*np.unique(Y_train, return_counts=True)))}\n")
        f.write(f"  Validation label distribution: {dict(zip(*np.unique(Y_val, return_counts=True)))}\n\n")
        f.write("Training results:\n")
        f.write(f"  Final train accuracy: {history.history['accuracy'][-1]:.4f}\n")
        f.write(f"  Final val accuracy: {history.history['val_accuracy'][-1]:.4f}\n")
        f.write(f"  Best val accuracy: {max(history.history['val_accuracy']):.4f}\n")
        f.write(f"  Final train loss: {history.history['loss'][-1]:.4f}\n")
        f.write(f"  Final val loss: {history.history['val_loss'][-1]:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(report + "\n")
        f.write("Confusion matrix:\n")
        f.write(str(cm) + "\n\n")
        f.write("Saved models:\n")
        f.write(f"  Full: {model_info['full_path']} ({model_info['full_size']:.2f} MB)\n")
        f.write(f"  Inference: {model_info['inference_path']} ({model_info['inference_size']:.2f} MB)\n")
        f.write(f"  Weights: {model_info['weights_path']} ({model_info['weights_size']:.2f} MB)\n")
        if model_info["tflite_size"] is not None:
            f.write(f"  TFLite: {model_info['tflite_path']} ({model_info['tflite_size']:.2f} MB)\n")
    print(f"✓ Training report saved to {path}")
    return path



# =============================================================================
# 13. ZIP AND DOWNLOAD HELPERS
# =============================================================================

def _zip_add_file(zipf: zipfile.ZipFile, file_path: str, added: set[str]) -> None:
    """Add one file to a zip archive if it exists and was not already added."""
    if not file_path:
        return

    if not os.path.isfile(file_path):
        print(f"Zip skipped missing file: {file_path}")
        return

    normalized = os.path.abspath(file_path)
    if normalized in added:
        return

    try:
        arcname = os.path.relpath(file_path, PROJECT_ROOT)
    except ValueError:
        arcname = os.path.basename(file_path)

    zipf.write(file_path, arcname)
    added.add(normalized)
    print(f"Zip added: {file_path} -> {arcname}")


def _zip_add_directory(zipf: zipfile.ZipFile, directory_path: str, added: set[str]) -> None:
    """Add all files from a directory to a zip archive if the directory exists."""
    if not directory_path or not os.path.isdir(directory_path):
        print(f"Zip skipped missing directory: {directory_path}")
        return

    for root, _, files in os.walk(directory_path):
        for filename in files:
            file_path = os.path.join(root, filename)
            _zip_add_file(zipf, file_path, added)


def create_results_zip(
    model_info: dict,
    viz_path: str,
    accuracy_path: str,
    history_path: str,
    report_path: str,
) -> str | None:
    """
    Create a zip package for the currently selected feature and side.

    The zip name automatically follows DATASET_NAME, for example:
      outputs/bad_bishops_white_results.zip
      outputs/pawn_islands_black_results.zip
    """
    if not CREATE_RESULTS_ZIP:
        print("CREATE_RESULTS_ZIP=False, skipping zip creation.")
        return None

    zip_path = str(OUTPUT_ROOT / f"{DATASET_NAME}_results.zip")
    added: set[str] = set()

    print("\n" + "=" * 80)
    print("CREATING RESULTS ZIP")
    print("=" * 80)
    print(f"Zip path: {zip_path}")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        # Core model files.
        _zip_add_file(zipf, model_info.get("inference_path", ""), added)
        _zip_add_file(zipf, model_info.get("full_path", ""), added)
        _zip_add_file(zipf, model_info.get("weights_path", ""), added)

        if model_info.get("tflite_size") is not None:
            _zip_add_file(zipf, model_info.get("tflite_path", ""), added)

        # Reports and plots.
        _zip_add_file(zipf, report_path, added)
        _zip_add_file(zipf, accuracy_path, added)
        _zip_add_file(zipf, viz_path, added)
        _zip_add_file(zipf, history_path, added)

        # Optional best checkpoint.
        if INCLUDE_BEST_CHECKPOINT_IN_ZIP:
            best_checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.keras")
            _zip_add_file(zipf, best_checkpoint_path, added)

        # Optional misclassified FEN files.
        if INCLUDE_MISCLASSIFIED_FENS_IN_ZIP:
            misclassified_dir = os.path.join(OUTPUT_DIR, "misclassified_fens")
            _zip_add_directory(zipf, misclassified_dir, added)

    zip_size = file_size_mb(zip_path)
    print(f"✓ Results zip created: {zip_path} ({zip_size:.2f} MB)")
    print("=" * 80 + "\n")
    return zip_path


def download_results_zip_to_laptop(zip_path: str | None) -> None:
    """
    Start an optional browser download when running in Google Colab.

    Outside Colab, the zip is created on disk and can be copied manually.
    """
    if not zip_path:
        return

    if not DOWNLOAD_RESULTS_ZIP_TO_LAPTOP:
        print(f"DOWNLOAD_RESULTS_ZIP_TO_LAPTOP=False. Zip is available at: {zip_path}")
        return

    try:
        from google.colab import files
    except ImportError:
        print("Automatic browser download is unavailable outside Google Colab.")
        print(f"Zip is available at: {zip_path}")
        return

    print(f"Starting browser download: {zip_path}")
    files.download(zip_path)



# =============================================================================
# 14. MAIN
# =============================================================================

def main() -> None:
    if LIST_FEATURES_AND_EXIT:
        list_available_features()
        return

    set_random_seeds(RANDOM_SEED)
    ensure_output_dirs()
    print_run_header()

    ensure_dataset_file_exists(NPZ_FILE_PATH)
    X, Y = load_npz_data(NPZ_FILE_PATH)
    validate_dataset(X, Y)

    # Split first, augment training only. This prevents validation leakage.
    X_train, X_val, Y_train, Y_val = train_test_split(
        X,
        Y,
        test_size=VALIDATION_SPLIT,
        random_state=SPLIT_RANDOM_STATE,
        stratify=Y,
    )

    print("\n" + "=" * 60)
    print("TRAIN / VALIDATION SPLIT")
    print("=" * 60)
    print(f"Training size before augmentation: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Training distribution before augmentation: {dict(zip(*np.unique(Y_train, return_counts=True)))}")
    print(f"Validation distribution: {dict(zip(*np.unique(Y_val, return_counts=True)))}")
    print("Validation data is never augmented.\n")

    if USE_DATA_AUGMENTATION:
        X_train, Y_train = augment_minority_classes(X_train, Y_train)

    print(f"Building model for {DATASET_NAME}: input={EXPECTED_SHAPE}, classes={NUM_CLASSES}")
    model = build_model(EXPECTED_SHAPE, NUM_CLASSES)
    model.summary()

    class_weights = get_class_weights(Y_train)
    callbacks, detailed_metrics = create_callbacks(X_val, Y_val)

    print("\n" + "=" * 80)
    print("STARTING TRAINING")
    print("=" * 80 + "\n")

    history = model.fit(
        X_train,
        Y_train,
        validation_data=(X_val, Y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    print("\n" + "=" * 80)
    print(f"Training stopped after {len(history.history['loss'])} epochs")
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print("=" * 80 + "\n")

    model_info = save_models(model)

    eval_model = model
    if VERIFY_SAVED_MODEL_LOAD:
        print(f"\nReloading saved model from {MODEL_SAVE_PATH} for evaluation...")
        eval_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
        print("Saved model reloaded successfully.\n")

    pred, pred_cls, cm, report = evaluate_model(eval_model, X_val, Y_val)
    viz_path, accuracy_path = create_visualizations(history, detailed_metrics, Y_train, Y_val, pred, cm)
    history_path = save_training_history(history)
    report_path = save_training_report(history, X_train, X_val, Y_train, Y_val, class_weights, report, cm, model_info)

    zip_path = create_results_zip(
        model_info=model_info,
        viz_path=viz_path,
        accuracy_path=accuracy_path,
        history_path=history_path,
        report_path=report_path,
    )
    download_results_zip_to_laptop(zip_path)

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Results folder: {OUTPUT_DIR}")
    print(f"Full model: {model_info['full_path']}")
    print(f"Inference model: {model_info['inference_path']}")
    print(f"Weights: {model_info['weights_path']}")
    if model_info["tflite_size"] is not None:
        print(f"TFLite: {model_info['tflite_path']}")
    print(f"Accuracy plot: {accuracy_path}")
    print(f"Comprehensive plot: {viz_path}")
    print(f"Training history: {history_path}")
    print(f"Training report: {report_path}")
    if zip_path:
        print(f"Results ZIP: {zip_path}")
    print(f"Misclassified FENs: {os.path.join(OUTPUT_DIR, 'misclassified_fens')}")
    print("=" * 80)


    

    #********************************
    #Disconnect Runtime after 5 min
    #********************************
    
    #from google.colab import runtime
    #import time
    #print(" Waiting 5 minutes before disconnecting runtime...")
    #time.sleep(300)
    #runtime.unassign()


if __name__ == "__main__":
    main()

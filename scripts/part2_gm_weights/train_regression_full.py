"""
Train logistic regression on GM pair dataset.
=============================================

Uses hardcoded feature functions from features.py. Each function has signature
    f(fen, color) -> int 0/1/2

For each pair in gm_pairs.csv we extract features for BOTH sides at BOTH the
post-GM-move and post-Alt-move positions. With N feature functions, this
produces 4*N raw columns and 2*N delta columns:

    For each feature f:
        f_w_gm   = f(fen_after_gm,  WHITE)
        f_b_gm   = f(fen_after_gm,  BLACK)
        f_w_alt  = f(fen_after_alt, WHITE)
        f_b_alt  = f(fen_after_alt, BLACK)
        delta_f_w = f_w_gm - f_w_alt
        delta_f_b = f_b_gm - f_b_alt

Then standard delta-dataset expansion: each pair becomes two rows, one with
positive deltas labeled 1 (GM's direction) and one with negated deltas
labeled 0 (rejected direction).

USAGE:
    # Starter: 3 features (whiteboard core)
    python train_regression_full.py --in gm_pairs.csv --features core

    # All 9 features
    python train_regression_full.py --in gm_pairs.csv --features all

    # Reuse cached features (skip slow re-extraction)
    python train_regression_full.py --skip-extract \
        --in gm_pairs_with_features.csv --features core

REQUIREMENTS:
    pip install pandas scikit-learn python-chess tqdm
"""

import argparse
import sys

import chess
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
from tqdm import tqdm

# Import user-provided feature functions
try:
    import features as F
except ImportError as e:
    sys.exit(f"Could not import features.py from current folder: {e}")


# ---------------------------------------------------------------------------
# Feature registry — (short_name_for_columns, function_object)
# ---------------------------------------------------------------------------
CORE_FEATURES = [
    ("dp",  F.count_double_pawns),
    ("bb",  F.count_bad_bishops),
    ("pi",  F.count_pawn_islands),
]

ALL_FEATURES = CORE_FEATURES + [
    ("rok", F.count_rooks_on_open_files),
    ("out", F.count_outpost_pieces),
    ("ks",  F.king_safety_score),
    ("cr",  F.are_rooks_connected),
    ("mob", F.piece_mobility_score),
    ("spa", F.space_advantage_score),
    ("cou", F.count_central_outposts), 
    ("kct", F.king_centralization),
    ("psp", F.count_passed_pawns),
    ("pro", F.count_prophylactic_pawns),
("kac", F.king_activity_score),
]


# ---------------------------------------------------------------------------
# Step 4: extract features for every FEN in the pairs CSV
# ---------------------------------------------------------------------------
def extract_features(df, feature_list):
    """Add 4*N raw columns and 2*N delta columns to df."""
    raw_cols = {}
    for short, _ in feature_list:
        for c in ("w", "b"):
            raw_cols[f"{short}_{c}_gm"]  = []
            raw_cols[f"{short}_{c}_alt"] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        fen_gm  = row["fen_after_gm"]
        fen_alt = row["fen_after_alt"]
        for short, fn in feature_list:
            raw_cols[f"{short}_w_gm" ].append(fn(fen_gm,  chess.WHITE))
            raw_cols[f"{short}_b_gm" ].append(fn(fen_gm,  chess.BLACK))
            raw_cols[f"{short}_w_alt"].append(fn(fen_alt, chess.WHITE))
            raw_cols[f"{short}_b_alt"].append(fn(fen_alt, chess.BLACK))

    df = df.copy()
    for k, v in raw_cols.items():
        df[k] = v

    for short, _ in feature_list:
        for c in ("w", "b"):
            df[f"delta_{short}_{c}"] = df[f"{short}_{c}_gm"] - df[f"{short}_{c}_alt"]

    return df


def get_delta_columns(feature_list):
    """Ordered list of delta column names for this feature set."""
    cols = ["delta_cp"]
    for short, _ in feature_list:
        for c in ("w", "b"):
            cols.append(f"delta_{short}_{c}")
    return cols


# ---------------------------------------------------------------------------
# Step 5: symmetric delta-dataset expansion
# ---------------------------------------------------------------------------
def build_delta_dataset(df, delta_columns):
    deltas = df[delta_columns].to_numpy(dtype=float)
    X = np.concatenate([deltas, -deltas], axis=0)
    y = np.concatenate([np.ones(len(deltas)), np.zeros(len(deltas))])
    return X, y


# ---------------------------------------------------------------------------
# Step 6 + 7: fit and report
# ---------------------------------------------------------------------------
def fit_and_report(X, y, feature_names):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
    model.fit(X_train, y_train)

    weights = dict(zip(feature_names, model.coef_[0]))
    bias = model.intercept_[0]

    # --- Raw weights ---
    print("=" * 68)
    print("LEARNED WEIGHTS (raw logistic regression coefficients)")
    print("=" * 68)
    name_width = max(len(n) for n in feature_names)
    for name in feature_names:
        w = weights[name]
        marker = "  ← (denominator in ranking formula)" if name == "delta_cp" else ""
        print(f"  W_{name:<{name_width}}  =  {w:+.6f}{marker}")
    print(f"  bias{' '*(name_width-2)}  =  {bias:+.6f}")
    print()

    if abs(bias) > 0.05:
        print(f"  ⚠ Bias is {bias:+.4f}; expected ~0 because the dataset")
        print(f"    is symmetric. Mild non-zero is OK; large is suspicious.")
        print()

    # --- Accuracy ---
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))
    test_ll   = log_loss(y_test, model.predict_proba(X_test))
    baseline  = log_loss(y_test, np.full(len(y_test), 0.5))
    print(f"Train accuracy:  {train_acc*100:.2f}%")
    print(f"Test accuracy:   {test_acc*100:.2f}%   (50% = random)")
    print(f"Test log-loss:   {test_ll:.4f}   (random baseline: {baseline:.4f})")
    print()

    # --- Step 7: normalized ranking formula ---
    print("=" * 68)
    print("RANKING FORMULA (normalized by W_CP)")
    print("=" * 68)
    if "delta_cp" not in weights:
        print("  delta_cp was excluded from this run (--no-cp), so there is no")
        print("  CP weight to normalize by. Read the raw weights above directly:")
        print("  they tell you how much each positional feature predicts the GM's")
        print("  direction WITHIN the filtered subset, with CP signal removed.")
        return model, weights

    w_cp = weights["delta_cp"]
    if abs(w_cp) < 1e-8:
        print("  ⚠ W_CP is ~0; cannot normalize. Inspect raw weights above.")
    else:
        print("  score = CP")
        for name in feature_names:
            if name == "delta_cp":
                continue
            ratio = weights[name] / w_cp
            base = name.replace("delta_", "").upper()
            print(f"        + ({ratio:+9.4f}) * {base}")
        print()
        print("  Each coefficient = centipawns per unit of that feature,")
        print("  according to GM choice patterns.")

    return model, weights


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", default="gm_pairs.csv")
    p.add_argument("--features", choices=["core", "all"], default="core",
                   help="'core' = 3 whiteboard features × 2 colors = 6 cols. "
                        "'all' = 9 features × 2 colors = 18 cols.")
    p.add_argument("--features-list", default=None,
                   help="Comma-separated list of exact delta-column names to use "
                        "(e.g., 'delta_ks_w,delta_ks_b,delta_rok_w'). Overrides --features.")
    p.add_argument("--cp-only", action="store_true",
                   help="Ignore all positional features; train on delta_cp ONLY. "
                        "Use this to establish a baseline before comparing with features.")
    p.add_argument("--no-cp", action="store_true",
                   help="EXCLUDE delta_cp from the features. Use this when "
                        "you've filtered the dataset by delta_cp sign (e.g. "
                        "gm_pairs_filtered.csv) to avoid label leakage.")
    p.add_argument("--out-features", default="gm_pairs_with_features.csv")
    p.add_argument("--skip-extract", action="store_true",
                   help="Reuse pre-extracted feature columns from --in.")
    args = p.parse_args()

    feature_list = ALL_FEATURES if args.features == "all" else CORE_FEATURES
    print(f"Feature set: {args.features} ({len(feature_list)} functions × 2 colors)")

    print(f"Loading {args.in_csv}...")
    df = pd.read_csv(args.in_csv)
    print(f"  Pairs: {len(df):,}")

    delta_columns = get_delta_columns(feature_list)

    if args.features_list:
        custom_cols = [c.strip() for c in args.features_list.split(",")]
        # Always include delta_cp unless --no-cp is set
        if "delta_cp" not in custom_cols and not args.no_cp:
            custom_cols = ["delta_cp"] + custom_cols
        delta_columns = custom_cols
        print(f"CUSTOM FEATURE LIST: {delta_columns}")

    if args.cp_only and args.no_cp:
        sys.exit("--cp-only and --no-cp are mutually exclusive.")

    if args.cp_only:
        delta_columns = ["delta_cp"]
        print("CP-ONLY MODE: ignoring all positional features.")

    if args.no_cp:
        delta_columns = [c for c in delta_columns if c != "delta_cp"]
        print("NO-CP MODE: excluding delta_cp from features (positional-only).")
        if not delta_columns:
            sys.exit("After --no-cp there are no features left. "
                     "Did you mean to also pass --features core or --features all?")

    if args.skip_extract:
        missing = [c for c in delta_columns if c not in df.columns]
        if missing:
            sys.exit(f"--skip-extract but missing columns: {missing}\n"
                     "Run without --skip-extract to compute them.")
        print("Using existing feature columns.")
    else:
        df = extract_features(df, feature_list)
        df.to_csv(args.out_features, index=False)
        print(f"Saved features to {args.out_features} "
              f"({len(df):,} rows × {len(df.columns)} cols)")

    print()
    print("Delta-feature distributions:")
    for col in delta_columns:
        m, s = df[col].mean(), df[col].std()
        nz = (df[col] != 0).mean() * 100
        print(f"  {col:<18} mean={m:+7.3f}  std={s:6.3f}  nonzero={nz:5.1f}%")
    print()

    X, y = build_delta_dataset(df, delta_columns)
    print(f"Delta-dataset: {X.shape[0]:,} rows × {X.shape[1]} features")
    print()

    fit_and_report(X, y, delta_columns)


if __name__ == "__main__":
    main()

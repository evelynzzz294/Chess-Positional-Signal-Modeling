"""
Train logistic regression on the GM pair dataset -- CP feature only.
====================================================================

Reads:    gm_pairs.csv   (one row per (GM_move, Alt_move) pair)
Outputs:  printed report with learned weight, accuracy, and diagnostics

THE LOGIC (matches whiteboard step 5-6):
    Each pair in gm_pairs.csv represents a comparison the GM made:
    "I had two reasonable moves; I chose this one over that one."

    For logistic regression we expand each pair into TWO symmetric training
    rows -- this is the "delta-dataset" from your whiteboard:

        Original pair: (gm_move=e2e4, alt_move=d2d4, delta_cp=+10)
        Training row 1: features=(+10,), label=1   "GM-direction: chosen"
        Training row 2: features=(-10,), label=0   "Alt-direction: rejected"

    The symmetric expansion is critical -- without it, all labels would be 1
    and logistic regression would have nothing to learn (no negative class).

    We then fit:  P(GM picks this direction) = sigmoid(W_CP * delta_cp + b)

    A POSITIVE W_CP means "GMs tend to pick the higher-CP move," which is
    what we'd expect even within our filtered "similar CP" pairs.

USAGE:
    python train_regression_cp.py --in gm_pairs.csv

REQUIREMENTS:
    pip install pandas scikit-learn
"""

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss


def build_delta_dataset(pairs_df):
    """
    Expand each pair into two symmetric rows.

    Returns (X, y) where X is a 2D array of features and y is a 1D array of
    0/1 labels. Each input pair contributes one row with label=1 (the
    GM-direction) and one with label=0 (the Alt-direction).
    """
    delta = pairs_df["delta_cp"].to_numpy()
    # Stack +delta with label 1 and -delta with label 0
    X = np.concatenate([delta, -delta]).reshape(-1, 1)
    y = np.concatenate([np.ones(len(delta)),  np.zeros(len(delta))])
    return X, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", default="gm_pairs.csv",
                   help="Input CSV from build_pairs.py")
    args = p.parse_args()

    # --- Load ---
    print(f"Loading {args.in_csv}...")
    df = pd.read_csv(args.in_csv)
    print(f"  Pairs: {len(df):,}")
    print(f"  Players represented: {df['player'].nunique()}")
    print(f"  Distinct positions:  {df['fen'].nunique():,}")
    print()

    # --- Quick sanity check on delta_cp distribution ---
    print("delta_cp distribution (positive = GM picked higher-CP move):")
    print(f"  mean:    {df['delta_cp'].mean():+.2f}")
    print(f"  median:  {df['delta_cp'].median():+.2f}")
    print(f"  min/max: {df['delta_cp'].min()} / {df['delta_cp'].max()}")
    pct_positive = (df["delta_cp"] > 0).mean() * 100
    pct_negative = (df["delta_cp"] < 0).mean() * 100
    pct_zero     = (df["delta_cp"] == 0).mean() * 100
    print(f"  pct positive: {pct_positive:5.1f}%   "
          f"pct negative: {pct_negative:5.1f}%   "
          f"pct zero: {pct_zero:5.1f}%")
    print()

    # --- Build delta-dataset (symmetric expansion) ---
    X, y = build_delta_dataset(df)
    print(f"After symmetric expansion: {len(X):,} training rows "
          f"({int(y.sum()):,} positive, {int((1-y).sum()):,} negative)")
    print()

    # --- Split into train/test so we can report honest generalization ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Fit logistic regression ---
    # Note: sklearn's default solver+regularization is fine for a 1-feature
    # problem with ~50k rows. We turn regularization off (C=1e10) because
    # we want the raw maximum-likelihood weight, not a shrunken estimate.
    model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    model.fit(X_train, y_train)

    W_cp = model.coef_[0][0]
    bias = model.intercept_[0]

    # --- Report ---
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Learned weight  W_CP = {W_cp:+.6f}")
    print(f"Learned bias    b    = {bias:+.6f}")
    print()
    print("Interpretation:")
    print(f"  Each +1 cp shift in delta_cp multiplies the odds of")
    print(f"  'GM picked this move' by exp({W_cp:.4f}) = {np.exp(W_cp):.4f}.")
    print()

    # Sanity: the bias SHOULD be ~0 because the dataset is exactly symmetric.
    # If it's far from 0, something's wrong with the expansion logic.
    if abs(bias) > 0.01:
        print(f"  ⚠ Bias is {bias:.4f}, expected ~0 (dataset is symmetric).")
        print(f"    Probably a small numerical artifact; not a concern unless huge.")
        print()

    # --- Accuracy ---
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))
    test_ll   = log_loss(y_test, model.predict_proba(X_test))
    baseline_ll = log_loss(y_test, np.full(len(y_test), 0.5))
    print(f"Train accuracy:  {train_acc*100:.2f}%")
    print(f"Test accuracy:   {test_acc*100:.2f}%   (50% = random guessing)")
    print(f"Test log-loss:   {test_ll:.4f}   (random baseline: {baseline_ll:.4f})")
    print()

    # --- Honest interpretation ---
    print("WHAT THIS MEANS:")
    if test_acc < 0.55:
        print("  CP alone barely predicts GM choices in this dataset.")
        print("  This is EXPECTED and is the whole point of the pipeline:")
        print("  we filtered to pairs with similar CPs, so CP has been")
        print("  largely 'used up' as a signal. Whatever predictive power")
        print("  remains has to come from features beyond CP -- i.e.,")
        print("  positional features A (pawn doubling), B (bad bishops),")
        print("  C (pawn islands), which we have not added yet.")
    elif test_acc < 0.65:
        print("  CP has modest predictive power even after filtering.")
        print("  Adding positional features A/B/C should improve this.")
    else:
        print("  CP is doing surprisingly well. This might mean the filter")
        print("  isn't strict enough -- the dataset still has CP signal we'd")
        print("  rather force the model to learn from positional features.")
    print()
    print("Next step: add columns for ΔA, ΔB, ΔC (positional features) to")
    print("the training data, refit, and see how much test accuracy improves.")


if __name__ == "__main__":
    main()

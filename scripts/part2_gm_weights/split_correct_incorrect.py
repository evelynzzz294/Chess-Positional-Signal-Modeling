"""
Split a pairs CSV into two files: one with correctly-classified pairs and
one with misclassified pairs, based on logistic regression predictions.

Uses the SAME train/test split convention as train_regression_full.py
(random_state=42, test_size=0.2). Predictions are made on the TEST SET only
— train-set predictions are 'cheating' (the model saw them) so we don't
output them.

A pair is "correctly classified" if BOTH expansion directions were predicted
correctly. A pair is "misclassified" if at least one direction was wrong.
(In practice, since the +delta row and -delta row are mirror images, the
model almost always gets both right or both wrong together.)

USAGE:
    python split_correct_incorrect.py \\
        --in gm_pairs_anand_balanced.csv \\
        --features delta_cp,delta_ks_self,delta_rok_self,delta_cr_self,delta_mob_self,delta_dp_self,delta_cou_self \\
        --out-correct correct_pairs.csv \\
        --out-incorrect incorrect_pairs.csv
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", required=True)
    p.add_argument("--features", required=True,
                   help="Comma-separated delta-column names to use as features.")
    p.add_argument("--out-correct", default="correct_pairs.csv")
    p.add_argument("--out-incorrect", default="incorrect_pairs.csv")
    args = p.parse_args()

    df = pd.read_csv(args.in_csv)
    n = len(df)
    print(f"Loaded {n:,} pairs from {args.in_csv}")

    feature_cols = [c.strip() for c in args.features.split(",")]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing feature columns: {missing}")
    print(f"Using {len(feature_cols)} features: {feature_cols}")
    print()

    # --- Symmetric expansion with bookkeeping ---
    deltas = df[feature_cols].to_numpy(dtype=float)
    X = np.concatenate([deltas, -deltas], axis=0)
    y = np.concatenate([np.ones(len(deltas)), np.zeros(len(deltas))])
    pair_idx = np.concatenate([np.arange(len(deltas)), np.arange(len(deltas))])

    # Same split as train_regression_full.py
    X_train, X_test, y_train, y_test, pair_train, pair_test = train_test_split(
        X, y, pair_idx, test_size=0.2, random_state=42, stratify=y
    )

    # Fit model on train, predict on test
    model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    correct = (preds == y_test)

    overall_acc = correct.mean()
    print(f"Test accuracy: {overall_acc*100:.2f}%")
    print(f"Test rows correct:   {correct.sum():,} of {len(y_test):,}")
    print(f"Test rows incorrect: {(~correct).sum():,} of {len(y_test):,}")
    print()

    # --- Aggregate per ORIGINAL pair ---
    # Each pair appears 0, 1, or 2 times in the test set (rare to be 0).
    # We classify the pair as "correct" only if ALL of its test rows were correct.
    pair_results = {}  # pair_idx -> list of True/False (correctness of each test row)
    for pidx, ok in zip(pair_test, correct):
        pair_results.setdefault(pidx, []).append(bool(ok))

    correct_pair_indices = [pidx for pidx, oks in pair_results.items() if all(oks)]
    wrong_pair_indices = [pidx for pidx, oks in pair_results.items() if not all(oks)]

    print(f"Unique pairs evaluated in test set: {len(pair_results):,}")
    print(f"  Both directions correct:   {len(correct_pair_indices):,}")
    print(f"  At least one wrong:        {len(wrong_pair_indices):,}")
    print()

    # --- Save the two files ---
    correct_df = df.iloc[correct_pair_indices].copy()
    wrong_df = df.iloc[wrong_pair_indices].copy()

    correct_df.to_csv(args.out_correct, index=False)
    wrong_df.to_csv(args.out_incorrect, index=False)

    print(f"✓ Wrote {args.out_correct}   ({len(correct_df):,} pairs)")
    print(f"✓ Wrote {args.out_incorrect} ({len(wrong_df):,} pairs)")


if __name__ == "__main__":
    main()

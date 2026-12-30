"""
Analyze misclassified pairs from the regression.

Trains the same regression as train_regression_full.py, then looks at WHICH
pairs the model got wrong. Specifically:

1. For each pair in the test set, we predict the GM-direction.
2. We compute the model's confidence (predicted probability).
3. We identify which pairs the model got most confidently wrong.
4. We look for patterns in those pairs: game phase, player color, which
   features were involved, etc.

USAGE:
    python analyze_errors.py --in gm_pairs_andersson_balanced_self.csv \\
        --features delta_cp,delta_ks_self,delta_rok_self,delta_cr_self,delta_mob_self,delta_dp_self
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
    p.add_argument("--out-errors", default="misclassified_pairs.csv",
                   help="Where to save the misclassified pairs (sorted by confidence).")
    p.add_argument("--top-n", type=int, default=50,
                   help="Number of most-confidently-wrong pairs to display.")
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

    # --- Build the delta dataset, but keep track of which ORIGINAL pair index
    #     each row corresponds to, so we can look up its metadata later. ---
    deltas = df[feature_cols].to_numpy(dtype=float)
    X = np.concatenate([deltas, -deltas], axis=0)
    y = np.concatenate([np.ones(len(deltas)), np.zeros(len(deltas))])
    # Original-pair-index lookup for each expanded row:
    pair_idx = np.concatenate([np.arange(len(deltas)), np.arange(len(deltas))])

    # Split into train/test (same random_state as the main script for consistency)
    X_train, X_test, y_train, y_test, pair_train, pair_test = train_test_split(
        X, y, pair_idx, test_size=0.2, random_state=42, stratify=y
    )

    # Fit model
    model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
    model.fit(X_train, y_train)

    # Predict on test set
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > 0.5).astype(int)
    correct = (preds == y_test)

    overall_acc = correct.mean()
    print(f"Test accuracy: {overall_acc*100:.2f}%")
    print(f"Misclassified: {(~correct).sum():,} of {len(y_test):,} test rows")
    print()

    # --- Pull out the original (non-expanded) pairs that were misclassified ---
    wrong_idx = np.where(~correct)[0]
    wrong_pair_idx = pair_test[wrong_idx]
    wrong_probs = probs[wrong_idx]
    wrong_labels = y_test[wrong_idx]
    # Confidence in wrong direction
    confidence = np.where(wrong_labels == 1, 1.0 - wrong_probs, wrong_probs)

    # Note: each pair_idx may appear up to twice (once per expansion direction).
    # We keep both rows because they can be informative separately.

    # Build a dataframe of misclassified-row info
    wrong_df = pd.DataFrame({
        "pair_idx":        wrong_pair_idx,
        "true_label":      wrong_labels.astype(int),
        "predicted_prob":  wrong_probs,
        "wrong_confidence": confidence,
    })

    # Look up original pair metadata for each wrong row
    meta_cols = [c for c in ["fen", "gm_move", "alt_move", "cp_gm", "cp_alt",
                              "delta_cp", "color", "ply", "player", "game_id"]
                 if c in df.columns]
    wrong_with_meta = wrong_df.merge(
        df[meta_cols].reset_index().rename(columns={"index": "pair_idx"}),
        on="pair_idx", how="left",
    )

    # Also attach the feature deltas used
    feat_meta = df[feature_cols].reset_index().rename(columns={"index": "pair_idx"})
    wrong_with_meta = wrong_with_meta.merge(feat_meta, on="pair_idx", how="left")

    # Save to CSV
    wrong_with_meta_sorted = wrong_with_meta.sort_values(
        "wrong_confidence", ascending=False
    )
    wrong_with_meta_sorted.to_csv(args.out_errors, index=False)
    print(f"✓ Wrote {args.out_errors}")
    print()

    # --- Pattern analyses ---
    print("=" * 68)
    print("PATTERN ANALYSIS: what do misclassified pairs have in common?")
    print("=" * 68)

    # The dataframe is "wrong_with_meta_sorted" -- but each underlying *pair*
    # appears up to twice. For per-pair stats, dedupe by pair_idx.
    per_pair = wrong_with_meta_sorted.drop_duplicates(subset="pair_idx").copy()
    print(f"Unique misclassified pairs (deduped): {len(per_pair):,}")
    print()

    # 1) Game phase via ply
    print("--- Game phase (ply distribution) ---")
    if "ply" in per_pair.columns:
        print(f"   Misclassified ply: mean={per_pair['ply'].mean():.1f}, "
              f"median={per_pair['ply'].median():.1f}")
        all_pairs = df[df.index.isin(pair_test)]  # subset of test set
        print(f"   All test pairs ply: mean={df['ply'].mean():.1f}, "
              f"median={df['ply'].median():.1f}")
        # Buckets
        buckets = [(20, 40, "opening"), (40, 70, "middlegame"), (70, 999, "endgame")]
        print()
        print(f"   {'Phase':<13} {'Wrong %':<10} {'All %':<10}")
        for lo, hi, name in buckets:
            w = ((per_pair["ply"] >= lo) & (per_pair["ply"] < hi)).mean() * 100
            a = ((df["ply"] >= lo) & (df["ply"] < hi)).mean() * 100
            print(f"   {name:<13} {w:>6.1f}%   {a:>6.1f}%")
    print()

    # 2) Color
    print("--- GM's color ---")
    if "color" in per_pair.columns:
        print(f"   Misclassified: {dict(per_pair['color'].value_counts())}")
        print(f"   All pairs:     {dict(df['color'].value_counts())}")
    print()

    # 3) Feature magnitude — when wrong, were features small (model had no info)?
    print("--- Feature magnitudes in misclassified pairs ---")
    print(f"   {'feature':<22} {'|val| in wrong':<18} {'|val| overall':<15}")
    for col in feature_cols:
        if col == "delta_cp":
            continue  # CP is near zero by construction in balanced data
        wrong_abs = per_pair[col].abs().mean()
        all_abs = df[col].abs().mean()
        ratio = wrong_abs / all_abs if all_abs > 0 else 0
        marker = "  ←less informative" if ratio < 0.7 else ""
        print(f"   {col:<22} {wrong_abs:>8.4f}        {all_abs:>8.4f}    {marker}")
    print()

    # 4) Most-confident wrong predictions (top N for manual inspection)
    print(f"--- Top {args.top_n} most-confidently-wrong rows ---")
    top = wrong_with_meta_sorted.head(args.top_n)
    display_cols = [c for c in ["wrong_confidence", "delta_cp", "ply", "color",
                                "gm_move", "alt_move"] + feature_cols
                    if c in top.columns]
    print(top[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()

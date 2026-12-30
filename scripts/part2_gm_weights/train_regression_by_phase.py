"""
Split a pairs CSV by game phase and run a separate logistic regression on each phase.

LEAKAGE CONTROLS:
  Default split is random 80/20 (random_state=42).
  Pass --group-cv to use StratifiedGroupKFold by game_id, which prevents:
    (a) the +delta and -delta expansion of the same pair from landing on
        opposite sides of the split (same pair shares game_id),
    (b) pairs from the same game appearing in both train and test.

USAGE:
    python train_regression_by_phase.py --in gm_pairs_andersson_balanced.csv \\
        --features delta_cp,delta_ks_self,... --min-signal 2 [--group-cv]
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, log_loss


def run_regression(df, feature_cols, label, args):
    """Train logistic regression on a single phase subset."""
    if len(df) < 100:
        print(f"\n--- {label}: SKIPPED (only {len(df)} pairs, too few) ---")
        return None

    deltas = df[feature_cols].to_numpy(dtype=float)
    X = np.concatenate([deltas, -deltas], axis=0)
    y = np.concatenate([np.ones(len(deltas)), np.zeros(len(deltas))])

    if args.group_cv:
        if "game_id" not in df.columns:
            raise SystemExit("--group-cv requires 'game_id' column in CSV.")
        # Same game_id for both the +delta and -delta expansion of each pair
        groups = np.concatenate([df["game_id"].values, df["game_id"].values])

        sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=42)
        fold_train_accs, fold_test_accs, fold_test_lls = [], [], []
        all_weights = []

        for fold_idx, (tr, te) in enumerate(sgkf.split(X, y, groups)):
            m = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
            m.fit(X[tr], y[tr])
            fold_train_accs.append(accuracy_score(y[tr], m.predict(X[tr])))
            fold_test_accs.append(accuracy_score(y[te], m.predict(X[te])))
            fold_test_lls.append(log_loss(y[te], m.predict_proba(X[te])))
            all_weights.append(m.coef_[0])

        train_acc = float(np.mean(fold_train_accs))
        test_acc = float(np.mean(fold_test_accs))
        test_acc_std = float(np.std(fold_test_accs))
        test_ll = float(np.mean(fold_test_lls))
        weights_mean = np.mean(all_weights, axis=0)
        weights_std = np.std(all_weights, axis=0)
        intercept = None
        split_type = f"StratifiedGroupKFold by game_id (n_folds={args.n_folds})"
        n_games = df["game_id"].nunique()
        extra = f", n_games={n_games:,}"
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        m = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
        m.fit(X_tr, y_tr)
        train_acc = accuracy_score(y_tr, m.predict(X_tr))
        test_acc = accuracy_score(y_te, m.predict(X_te))
        test_acc_std = None
        test_ll = log_loss(y_te, m.predict_proba(X_te))
        weights_mean = m.coef_[0]
        weights_std = None
        intercept = m.intercept_[0]
        split_type = "random 80/20 (random_state=42)   [WARNING: same pair's +/-delta can leak across split]"
        extra = ""

    print(f"\n{'='*72}")
    print(f"{label}  (n = {len(df):,} pairs, expanded = {len(X):,} rows{extra})")
    print(f"Split: {split_type}")
    print(f"{'='*72}")
    print(f"Train accuracy: {train_acc*100:.2f}%")
    if test_acc_std is not None:
        print(f"Test accuracy:  {test_acc*100:.2f}%  (+/- {test_acc_std*100:.2f}% across folds)")
    else:
        print(f"Test accuracy:  {test_acc*100:.2f}%")
    print(f"Test log-loss:  {test_ll:.4f}  (random baseline 0.6931)")
    print()
    print("Learned weights:" + ("  (mean +/- std across folds)" if weights_std is not None else ""))
    for i, name in enumerate(feature_cols):
        w = weights_mean[i]
        marker = "  <--" if abs(w) > 0.3 else ""
        if weights_std is not None:
            print(f"  W_{name:<25} = {w:+.4f} +/- {weights_std[i]:.4f}{marker}")
        else:
            print(f"  W_{name:<25} = {w:+.4f}{marker}")
    if intercept is not None:
        print(f"  bias                      = {intercept:+.4f}")

    return {"label": label, "n": len(df), "test_acc": test_acc,
            "test_acc_std": test_acc_std,
            "weights": dict(zip(feature_cols, weights_mean))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--informative-only", action="store_true")
    p.add_argument("--min-signal", type=float, default=None)
    p.add_argument("--opening-max-ply", type=int, default=40)
    p.add_argument("--middlegame-max-ply", type=int, default=70)
    p.add_argument("--group-cv", action="store_true",
                   help="Use StratifiedGroupKFold by game_id instead of random split. "
                        "Prevents both +/-delta leakage within pair and cross-game leakage.")
    p.add_argument("--n-folds", type=int, default=5)
    args = p.parse_args()

    df = pd.read_csv(args.in_csv)
    feature_cols = [c.strip() for c in args.features.split(",")]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing feature columns: {missing}")

    print(f"Loaded {len(df):,} pairs from {args.in_csv}")
    print(f"Features: {feature_cols}")
    if args.group_cv and "game_id" in df.columns:
        print(f"Unique games: {df['game_id'].nunique():,}")

    if "ply" not in df.columns:
        raise SystemExit("CSV missing 'ply' column.")

    positional_cols = [c for c in feature_cols if c != "delta_cp"]
    if positional_cols and (args.informative_only or args.min_signal is not None):
        signal = df[positional_cols].abs().sum(axis=1)
        threshold = args.min_signal if args.min_signal is not None else 1e-9
        tag = f"--min-signal {threshold}" if args.min_signal is not None else "--informative-only"
        print(f"\nApplying {tag}: keep pairs where sum of |positional deltas| >= {threshold}")
        mask = signal >= threshold
        print(f"  Dropped {(~mask).sum():,}, remaining: {mask.sum():,}")
        df = df[mask].copy()

    op = df[(df["ply"] >= 20) & (df["ply"] < args.opening_max_ply)]
    mg = df[(df["ply"] >= args.opening_max_ply) & (df["ply"] < args.middlegame_max_ply)]
    eg = df[df["ply"] >= args.middlegame_max_ply]

    print(f"\nPhase split:")
    print(f"  Opening    (ply 20-{args.opening_max_ply}):  {len(op):,}")
    print(f"  Middlegame (ply {args.opening_max_ply}-{args.middlegame_max_ply}): {len(mg):,}")
    print(f"  Endgame    (ply {args.middlegame_max_ply}+):    {len(eg):,}")

    results = []
    for sub, label in [(op, "OPENING"), (mg, "MIDDLEGAME"), (eg, "ENDGAME"),
                       (df, "ALL PHASES (combined)")]:
        r = run_regression(sub, feature_cols, label, args)
        if r: results.append(r)

    print(f"\n{'='*72}")
    print("SUMMARY")
    print(f"{'='*72}")
    print(f"{'Phase':<28} {'n_pairs':<10} {'Test acc':<10}")
    for r in results:
        std_str = f" +/- {r['test_acc_std']*100:.2f}%" if r['test_acc_std'] else ""
        print(f"  {r['label']:<26} {r['n']:<10,} {r['test_acc']*100:.2f}%{std_str}")


if __name__ == "__main__":
    main()
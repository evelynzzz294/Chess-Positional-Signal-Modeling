"""
Balance the pair dataset so that the distribution of delta_cp is symmetric
around 0 (equal counts AND matching magnitudes for positive/negative pairs).

WHY: GMs tend to pick the higher-CP move slightly more often than chance, AND
they tend to pick MUCH higher CP when they agree with Stockfish but only
SLIGHTLY worse CP when they deviate. Both effects make CP a strong predictor.
By stratifying on |delta_cp| we neutralize both effects, forcing the
regression to find predictive signal in positional features only.

METHOD: Stratified downsampling.
  - Bucket pairs by |delta_cp| in bins of width BIN_WIDTH (default 3).
  - In each bucket, match positive and negative counts (drop majority).
  - Optionally drop ties.

USAGE:
    python balance_delta_cp.py --in gm_pairs_andersson_qt.csv \\
                               --out gm_pairs_andersson_balanced.csv \\
                               --drop-ties
"""

import argparse
import numpy as np
import pandas as pd


BIN_WIDTH = 3  # centipawn-bin width for stratification


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--drop-ties", action="store_true",
                   help="Drop delta_cp == 0 pairs entirely (cleaner balance).")
    p.add_argument("--bin-width", type=int, default=BIN_WIDTH,
                   help=f"Width of |delta_cp| bins for stratification (default {BIN_WIDTH}).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.in_csv)
    n_total = len(df)
    print(f"Loaded {n_total:,} pairs from {args.in_csv}")
    print(f"  mean delta_cp before: {df['delta_cp'].mean():+.3f}")
    print(f"  positive: {(df['delta_cp']>0).sum():,}  "
          f"negative: {(df['delta_cp']<0).sum():,}  "
          f"zero: {(df['delta_cp']==0).sum():,}")
    print()

    # Drop ties if requested
    nonzero = df[df["delta_cp"] != 0].copy()
    zero_df = df[df["delta_cp"] == 0]

    # Bucket each pair by |delta_cp|
    nonzero["abs_cp_bin"] = (np.abs(nonzero["delta_cp"]) // args.bin_width).astype(int)

    # For each bin, equalize positive and negative counts
    kept_chunks = []
    rng = np.random.RandomState(args.seed)
    print(f"Stratified balancing in bins of {args.bin_width} centipawns:")
    print(f"  {'bin':<8} {'pos':<8} {'neg':<8} {'kept_each':<10}")
    for bin_id, grp in nonzero.groupby("abs_cp_bin"):
        pos = grp[grp["delta_cp"] > 0]
        neg = grp[grp["delta_cp"] < 0]
        n_keep = min(len(pos), len(neg))
        if n_keep == 0:
            continue
        kept_pos = pos.sample(n=n_keep, random_state=rng.randint(1_000_000_000))
        kept_neg = neg.sample(n=n_keep, random_state=rng.randint(1_000_000_000))
        kept_chunks.append(kept_pos)
        kept_chunks.append(kept_neg)
        cp_low = bin_id * args.bin_width
        cp_high = (bin_id + 1) * args.bin_width - 1
        print(f"  [{cp_low:>2}-{cp_high:>2}]   {len(pos):<8} {len(neg):<8} {n_keep}")

    balanced = pd.concat(kept_chunks, ignore_index=True)
    if not args.drop_ties and len(zero_df) > 0:
        balanced = pd.concat([balanced, zero_df], ignore_index=True)

    # Shuffle and drop helper column
    if "abs_cp_bin" in balanced.columns:
        balanced = balanced.drop(columns=["abs_cp_bin"])
    balanced = balanced.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    print()
    print(f"After balancing:")
    print(f"  positive: {(balanced['delta_cp']>0).sum():,}  "
          f"negative: {(balanced['delta_cp']<0).sum():,}  "
          f"zero: {(balanced['delta_cp']==0).sum():,}")
    print(f"  mean delta_cp after:  {balanced['delta_cp'].mean():+.3f}  "
          f"(target: 0.000)")
    print(f"  total pairs: {len(balanced):,} (was {n_total:,})")
    print()

    if abs(balanced['delta_cp'].mean()) > 0.5:
        print(f"  ⚠ Mean is still {balanced['delta_cp'].mean():+.3f}. "
              f"Try smaller --bin-width.")
    else:
        print(f"  ✓ Mean is close to 0. CP has been effectively neutralized.")
    print()

    balanced.to_csv(args.out, index=False)
    print(f"✓ Wrote {args.out}")
    print()
    print("Next steps:")
    print(f"  # Baseline -- should be ~50% if balance is good:")
    print(f"  python train_regression_full.py --in {args.out} --skip-extract --cp-only")
    print(f"  # Full -- accuracy above 50% comes from positional features:")
    print(f"  python train_regression_full.py --in {args.out} --skip-extract --features all")


if __name__ == "__main__":
    main()

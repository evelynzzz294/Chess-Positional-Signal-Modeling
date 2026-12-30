"""
Add "self-perspective" feature columns to a pairs CSV.

For each pair, the existing _w and _b feature columns describe White's and
Black's structural state. But Andersson plays both colors, so the meaning
of "_w" depends on which side he was on:
    - If Andersson is white  : _w is HIS side, _b is OPPONENT's
    - If Andersson is black  : _w is OPPONENT's, _b is HIS side

This script creates new columns "_self" that always describe the GM's side:
    delta_dp_self  = delta_dp_w if color=='white' else delta_dp_b
    (same for all 9 features)

This produces 9 "self" delta columns. Use them in the regression with
    --features-list delta_cp,delta_dp_self,delta_bb_self,...

USAGE:
    python add_self_features.py --in gm_pairs_andersson_balanced.csv \
                                --out gm_pairs_andersson_balanced_self.csv
"""

import argparse
import pandas as pd


# The 9 feature concepts we have _w / _b columns for.
FEATURE_SHORT_NAMES = ["dp", "bb", "pi", "rok", "out", "ks", "cr", "mob", "spa", "cou", "kct", "psp", "pro", "kac", "kingm", "proph"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.in_csv)
    n = len(df)
    print(f"Loaded {n:,} pairs from {args.in_csv}")

    # Verify the 'color' column exists and contains expected values
    if "color" not in df.columns:
        raise SystemExit("Missing 'color' column in input CSV.")
    color_counts = df["color"].value_counts()
    print(f"Color distribution: {dict(color_counts)}")
    print()

    # For each feature concept, pick the right delta_*_w or delta_*_b based on color
    # color == 'white' -> use _w   (Andersson's own side)
    # color == 'black' -> use _b
    is_white = (df["color"] == "white").to_numpy()
    is_black = (df["color"] == "black").to_numpy()

    if not (is_white | is_black).all():
        other = df[~(is_white | is_black)]["color"].unique()
        raise SystemExit(f"Unexpected color values: {other}")

    new_cols = {}
    for short in FEATURE_SHORT_NAMES:
        col_w = f"delta_{short}_w"
        col_b = f"delta_{short}_b"
        if col_w not in df.columns or col_b not in df.columns:
            print(f"  ⚠ Skipping {short}: columns {col_w} and/or {col_b} missing")
            continue
        # Where color is white, use the _w column; where black, use the _b column
        new_col = df[col_w].where(is_white, df[col_b])
        new_cols[f"delta_{short}_self"] = new_col.values

    out_df = df.copy()
    for k, v in new_cols.items():
        out_df[k] = v

    print(f"Added {len(new_cols)} self-perspective columns:")
    for k in new_cols:
        nz = (out_df[k] != 0).mean() * 100
        m = out_df[k].mean()
        s = out_df[k].std()
        print(f"  {k:<22} mean={m:+.4f}  std={s:.3f}  nonzero={nz:.1f}%")
    print()

    out_df.to_csv(args.out, index=False)
    print(f"✓ Wrote {args.out} ({len(out_df):,} rows × {len(out_df.columns)} cols)")
    print()
    print("Next step (all 9 self features + CP):")
    print(f"  python train_regression_full.py --in {args.out} --skip-extract \\")
    print(f"    --features-list delta_cp,"
          + ",".join(f"delta_{s}_self" for s in FEATURE_SHORT_NAMES))


if __name__ == "__main__":
    main()

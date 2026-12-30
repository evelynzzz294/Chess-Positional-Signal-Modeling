"""
Add move-based features to a `*_with_features.csv` file.

MOTIVATION: Some features depend on the MOVE itself (which piece moved,
whether it was a king move, whether it was prophylactic), not just the
resulting position. These can't fit the existing `f(fen, color) -> int`
pipeline. This script adds them as additional columns to the existing CSV.

The new columns it adds (for each row):
    kingm_w_gm,  kingm_w_alt,  kingm_b_gm,  kingm_b_alt   -- is_king_move
    proph_w_gm,  proph_w_alt,  proph_b_gm,  proph_b_alt   -- is_prophylactic_pawn_move

Plus the delta columns:
    delta_kingm_w, delta_kingm_b, delta_proph_w, delta_proph_b

NOTE: because the value of "did this move involve a king" depends on which
side moved, kingm_w_gm means "the gm move was made by white and was a king
move" (only nonzero when color=white). Similarly for others. We compute it
for both colors so the existing add_self_features.py logic handles the
GM-perspective conversion correctly.

USAGE:
    python add_move_features.py --in gm_pairs_andersson_with_features.csv \\
                                --out gm_pairs_andersson_with_features.csv

(You can use the same input and output filename to overwrite in place.)
"""

import argparse
import chess
import pandas as pd
from tqdm import tqdm


def is_king_move_from_fen(fen, move_uci):
    """1 if the move is a king move (regardless of color), else 0."""
    try:
        board = chess.Board(fen)
        move = chess.Move.from_uci(move_uci)
        piece = board.piece_at(move.from_square)
        return 1 if (piece and piece.piece_type == chess.KING) else 0
    except Exception:
        return 0


def is_prophylactic_move(fen, move_uci):
    """
    1 if the move is a flank pawn push to rank 3/6 that newly attacks
    a square an opponent minor piece (B/N) is eyeing.
    Color is inferred from whose move it is in the FEN.
    """
    try:
        board = chess.Board(fen)
        move = chess.Move.from_uci(move_uci)
        piece = board.piece_at(move.from_square)
        if piece is None or piece.piece_type != chess.PAWN:
            return 0
        color = piece.color

        dst_rank = chess.square_rank(move.to_square)
        dst_file = chess.square_file(move.to_square)
        target_rank = 2 if color == chess.WHITE else 5
        flank_files = {0, 1, 6, 7}
        if dst_rank != target_rank or dst_file not in flank_files:
            return 0

        opp = not color
        opp_minor_attacks = chess.SquareSet()
        for sq in chess.SQUARES:
            p = board.piece_at(sq)
            if p and p.color == opp and p.piece_type in (chess.KNIGHT, chess.BISHOP):
                opp_minor_attacks |= board.attacks(sq)

        df = 1 if color == chess.WHITE else -1
        new_attacks = chess.SquareSet()
        for file_offset in (-1, 1):
            af = dst_file + file_offset
            ar = dst_rank + df
            if 0 <= af <= 7 and 0 <= ar <= 7:
                new_attacks.add(chess.square(af, ar))

        return 1 if (new_attacks & opp_minor_attacks) else 0
    except Exception:
        return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df):,} pairs from {args.in_csv}")
    print()

    if not all(c in df.columns for c in ["fen", "gm_move", "alt_move", "color"]):
        raise SystemExit("Input CSV must have columns: fen, gm_move, alt_move, color")

    # Compute move features for GM and alt moves
    # Both as raw values, color-determined
    kingm_gm_list  = []
    kingm_alt_list = []
    proph_gm_list  = []
    proph_alt_list = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing move features"):
        kingm_gm_list.append(is_king_move_from_fen(row["fen"], row["gm_move"]))
        kingm_alt_list.append(is_king_move_from_fen(row["fen"], row["alt_move"]))
        proph_gm_list.append(is_prophylactic_move(row["fen"], row["gm_move"]))
        proph_alt_list.append(is_prophylactic_move(row["fen"], row["alt_move"]))

    df = df.copy()

    # Track per-color: only assign nonzero if the moving color matches.
    # color column is 'white' or 'black' — the GM's color
    is_white = (df["color"] == "white").to_numpy()

    # kingm_w_gm = is_king_move when white moved
    df["kingm_w_gm"]   = [v if w else 0 for v, w in zip(kingm_gm_list,  is_white)]
    df["kingm_w_alt"]  = [v if w else 0 for v, w in zip(kingm_alt_list, is_white)]
    df["kingm_b_gm"]   = [v if not w else 0 for v, w in zip(kingm_gm_list,  is_white)]
    df["kingm_b_alt"]  = [v if not w else 0 for v, w in zip(kingm_alt_list, is_white)]

    df["proph_w_gm"]   = [v if w else 0 for v, w in zip(proph_gm_list,  is_white)]
    df["proph_w_alt"]  = [v if w else 0 for v, w in zip(proph_alt_list, is_white)]
    df["proph_b_gm"]   = [v if not w else 0 for v, w in zip(proph_gm_list,  is_white)]
    df["proph_b_alt"]  = [v if not w else 0 for v, w in zip(proph_alt_list, is_white)]

    # Delta columns (gm - alt)
    df["delta_kingm_w"] = df["kingm_w_gm"] - df["kingm_w_alt"]
    df["delta_kingm_b"] = df["kingm_b_gm"] - df["kingm_b_alt"]
    df["delta_proph_w"] = df["proph_w_gm"] - df["proph_w_alt"]
    df["delta_proph_b"] = df["proph_b_gm"] - df["proph_b_alt"]

    # Stats
    print()
    print("New column stats:")
    for c in ["delta_kingm_w", "delta_kingm_b", "delta_proph_w", "delta_proph_b"]:
        nz = (df[c] != 0).mean() * 100
        m  = df[c].mean()
        print(f"  {c:<20} mean={m:+.4f}  nonzero={nz:.1f}%")

    df.to_csv(args.out, index=False)
    print()
    print(f"✓ Wrote {args.out}")


if __name__ == "__main__":
    main()

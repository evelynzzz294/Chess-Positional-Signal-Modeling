"""
Build training pairs for logistic regression from GM FENs.
==========================================================

Reads:    gm_fens.csv      (FENs + GM's actual move, from extract_gm_fens.py)
Writes:   gm_pairs.csv     (one row per (GM_move, Alt_move) pair)

What each row of the output represents:
    For a single GM position, Stockfish's top-N candidate moves included BOTH
    the move the GM actually played AND at least one alternative with a similar
    CP score. We emit one row per such (GM, Alt) pairing.

ROBUSTNESS FEATURES:
  - Stockfish can hang or crash during long runs. We catch timeouts/errors,
    restart the engine process automatically, and keep going.
  - Output is flushed to disk after every position, so a hard crash (e.g.
    laptop sleep) loses at most one position of work.
  - If you re-run with the same --out file, the script detects already-
    processed FENs from previous runs and skips them. So you can stop and
    resume safely.

USAGE (Windows PowerShell, run from the folder where gm_fens.csv lives):
    python build_pairs.py --in gm_fens.csv --out gm_pairs.csv ^
        --stockfish "C:/Users/evezh/ChessApp/stockfish/stockfish-windows-x86-64-avx2.exe" ^
        --limit 500

    Drop --limit to process all rows. Re-run the same command after a crash
    to resume from where it left off.

REQUIREMENTS:
    pip install python-chess pandas tqdm
"""

import argparse
import asyncio
import csv
import os
import sys
from pathlib import Path

import chess
import chess.engine
import pandas as pd
from tqdm import tqdm


# ---------------------------------------------------------------------------
# FILTER CONSTANTS  --  tune these to change how strict the pair-building is.
# ---------------------------------------------------------------------------
MULTIPV          = 5     # how many candidate moves to ask Stockfish for
THINK_TIME_SEC   = 0.5   # seconds Stockfish thinks per position
MAX_DELTA_CP     = 30    # max |CP_GM - CP_Alt| to consider moves "similar"
MAX_ABS_CP       = 400   # skip positions where one side is already winning


# ---------------------------------------------------------------------------
# Per-position analysis
# ---------------------------------------------------------------------------
def analyze_position(board, gm_move_uci, engine_holder, stockfish_path):
    """
    Returns (pairs_list, reason_str).

    engine_holder is a one-element list [engine] so we can swap in a fresh
    Stockfish process if the current one hangs, without breaking the caller's
    reference to it.

    Reason codes:
        "kept"           - position passed all filters, pairs were emitted
        "engine_error"   - Stockfish hung or crashed (engine was restarted)
        "mate"           - filter 1: a candidate had a mate score
        "no_candidates"  - filter 1.5: Stockfish returned no usable PVs
        "lopsided"       - filter 2: |best CP| > MAX_ABS_CP
        "gm_not_top"     - filter 3: GM's move not in Stockfish's top-N
        "no_close_alt"   - filter 4: no alternative within MAX_DELTA_CP

    Filter conditions (in order):
      1. Skip if Stockfish returns a mate score for ANY top candidate.
      2. Skip if |best CP| > MAX_ABS_CP (lopsided).
      3. Skip if the GM's actual move is NOT among Stockfish's top candidates.
      4. Skip if no alternative move is within MAX_DELTA_CP of the GM's move.
    """
    # --- Run Stockfish (with restart-on-hang) ---
    try:
        result = engine_holder[0].analyse(
            board,
            chess.engine.Limit(time=THINK_TIME_SEC),
            multipv=MULTIPV,
        )
    except (chess.engine.EngineError,
            chess.engine.EngineTerminatedError,
            BrokenPipeError,
            TimeoutError,
            asyncio.TimeoutError) as e:
        # Stockfish hung or died. Kill it and start a fresh one.
        print(f"\n  ⚠ Stockfish issue ({type(e).__name__}); restarting engine...")
        try:
            engine_holder[0].quit()
        except Exception:
            pass
        engine_holder[0] = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        return [], "engine_error"

    # --- Filter 1: mate score anywhere in top-N ---
    for entry in result:
        if entry["score"].relative.is_mate():
            return [], "mate"

    # --- Extract (move_uci, cp) for each candidate ---
    candidates = []
    for entry in result:
        if not entry.get("pv"):
            continue
        cp = entry["score"].relative.score()
        if cp is None:
            continue
        candidates.append((entry["pv"][0].uci(), cp))

    if not candidates:
        return [], "no_candidates"

    # --- Filter 2: lopsided position ---
    best_cp = candidates[0][1]
    if abs(best_cp) > MAX_ABS_CP:
        return [], "lopsided"

    # --- Filter 3: GM move must be among candidates ---
    gm_match = [(uci, cp) for uci, cp in candidates if uci == gm_move_uci]
    if not gm_match:
        return [], "gm_not_top"
    cp_gm = gm_match[0][1]

    # --- Filter 4: build pairs with |delta CP| small enough ---
    pairs = []
    for alt_uci, cp_alt in candidates:
        if alt_uci == gm_move_uci:
            continue
        delta = cp_gm - cp_alt
        if abs(delta) > MAX_DELTA_CP:
            continue
        pairs.append({
            "fen":           board.fen(),
            "gm_move":       gm_move_uci,
            "alt_move":      alt_uci,
            "cp_gm":         cp_gm,
            "cp_alt":        cp_alt,
            "delta_cp":      delta,
            "fen_after_gm":  push_and_fen(board, gm_move_uci),
            "fen_after_alt": push_and_fen(board, alt_uci),
        })

    if not pairs:
        return [], "no_close_alt"
    return pairs, "kept"


def push_and_fen(board, move_uci):
    """Return the FEN that results from playing move_uci on a copy of board."""
    b = board.copy()
    b.push_uci(move_uci)
    return b.fen()


# ---------------------------------------------------------------------------
# Resume support: read FENs already processed in a prior run
# ---------------------------------------------------------------------------
def load_already_processed(out_csv_path):
    """
    Return the set of input FENs that already appear in out_csv (from a prior
    run). If the file doesn't exist, return an empty set.

    Note: an input FEN that produced NO pairs (e.g. was filtered out) won't
    appear in the output file, so on resume we'll re-process it. That's a
    small inefficiency but acceptable -- it costs us at most one Stockfish
    call per previously-filtered position.
    """
    if not os.path.exists(out_csv_path):
        return set()
    try:
        prior = pd.read_csv(out_csv_path, usecols=["fen"])
        return set(prior["fen"].unique())
    except Exception as e:
        print(f"  ⚠ Could not read prior output ({e}); starting fresh.")
        return set()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", default="gm_fens.csv")
    p.add_argument("--out", default="gm_pairs.csv")
    p.add_argument("--stockfish", required=True)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    # Load input
    df = pd.read_csv(args.in_csv)
    if args.limit:
        df = df.head(args.limit)
    print(f"Loaded {len(df):,} positions from {args.in_csv}")

    # Resume: skip positions already in output file
    already_done = load_already_processed(args.out)
    if already_done:
        before = len(df)
        df = df[~df["fen"].isin(already_done)].reset_index(drop=True)
        print(f"  Resuming: {before-len(df):,} positions already processed; "
              f"{len(df):,} remaining.")

    if len(df) == 0:
        print("Nothing to do. Output file already covers all input positions.")
        return

    # Start Stockfish
    if not Path(args.stockfish).exists():
        sys.exit(f"Stockfish binary not found at: {args.stockfish}")
    engine_holder = [chess.engine.SimpleEngine.popen_uci(args.stockfish)]
    print(f"Stockfish started: {args.stockfish}")
    print(f"Filter settings: multipv={MULTIPV}, think_time={THINK_TIME_SEC}s, "
          f"max_delta_cp={MAX_DELTA_CP}, max_abs_cp={MAX_ABS_CP}")

    # Stats
    n_positions_kept = 0
    n_pairs_total = 0
    reason_counts = {
        "kept": 0, "malformed_fen": 0, "engine_error": 0,
        "mate": 0, "no_candidates": 0, "lopsided": 0,
        "gm_not_top": 0, "no_close_alt": 0,
    }

    # Open output in APPEND mode if we're resuming; otherwise WRITE mode
    file_mode = "a" if already_done else "w"
    needs_header = not already_done

    with open(args.out, file_mode, newline="", encoding="utf-8") as fout:
        writer = None  # initialized once we know columns

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Analyzing"):
            try:
                board = chess.Board(row["fen"])
            except ValueError:
                reason_counts["malformed_fen"] += 1
                continue

            pairs, reason = analyze_position(
                board, row["move_played"], engine_holder, args.stockfish
            )
            reason_counts[reason] += 1

            if not pairs:
                continue

            n_positions_kept += 1
            for pair in pairs:
                pair["player"]  = row["player"]
                pair["color"]   = row["color"]
                pair["game_id"] = row["game_id"]
                pair["ply"]     = row["ply"]

                if writer is None:
                    writer = csv.DictWriter(fout, fieldnames=list(pair.keys()))
                    if needs_header:
                        writer.writeheader()
                writer.writerow(pair)
                n_pairs_total += 1

            # Flush to disk after every position (cheap; protects against crashes)
            fout.flush()

    try:
        engine_holder[0].quit()
    except Exception:
        pass

    # Summary
    total = len(df)
    print()
    print(f"✓ Done. Wrote {args.out}")
    print(f"  Input positions (this run): {total:,}")
    print(f"  Positions kept:             {n_positions_kept:,}  "
          f"({n_positions_kept/total*100:.1f}%)")
    print(f"  Total pairs emitted:        {n_pairs_total:,}")
    if n_positions_kept:
        print(f"  Avg pairs per kept pos:     {n_pairs_total/n_positions_kept:.2f}")
    print()
    print("  Per-reason breakdown:")
    for reason, count in sorted(reason_counts.items(), key=lambda kv: -kv[1]):
        pct = count / total * 100 if total else 0
        print(f"    {reason:<15} {count:>6,}  ({pct:>5.1f}%)")


if __name__ == "__main__":
    main()

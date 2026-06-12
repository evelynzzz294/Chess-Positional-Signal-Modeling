"""
Build compact rook-on-open-file datasets from PGN files.

This script reads one or more PGN files, replays the mainline positions, and
creates side-specific compact board-only FEN datasets for rook activity on open
or semi-open files. By default, a selected-side rook is counted when its file has
no selected-side pawns. The compact FEN keeps selected-side rooks and selected-
side pawns by default.

Labels:
    0 = no selected-side rooks on own-open files
    1 = one selected-side rook on an own-open file
    2 = two or more selected-side rooks on own-open files

Outputs:
    {OUTPUT_PREFIX}_white.csv
    {OUTPUT_PREFIX}_black.csv

Output columns:
    side          : "white" or "black"
    fen           : compact board-only FEN used for model training
    category      : integer class label
    count         : number of raw PGN positions mapped to this compact FEN/category
    raw_fen_count : number of distinct raw board FENs mapped to this compact row
    synthetic     : optional flag for generated augmentation rows

Requirements:
    python-chess, pandas
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import math
import random
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import chess
import chess.pgn
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================

# Choose: "white", "black", or "both"
SIDE_TO_ANALYZE = "both"

# Repository-relative paths. Put PGN files in data/raw_pgn/ by default.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "scripts" else SCRIPT_DIR
PGN_DIR = PROJECT_ROOT / "data" / "raw_pgn"
OUTPUT_DIR = PROJECT_ROOT / "data" / "csv"
PGN_FILES = sorted(PGN_DIR.glob("*.pgn"))
OUTPUT_PREFIX = "rook_open_file"

# When SIDE_TO_ANALYZE = "both", save only separate side files by default:
#     rook_open_file_white.csv
#     rook_open_file_black.csv
# Set True only if you also want one master file with both sides together.
SAVE_COMBINED_BOTH_FILE = False
SAVE_SEPARATE_SIDE_FILES = True

# If None, read every game. Use a small integer for quick tests.
MAX_GAMES_PER_FILE: Optional[int] = None

# Include starting position before moves are played.
INCLUDE_INITIAL_POSITION = True

# Filtering policy.
# Keep all category-2 rows because two rooks on open files can be rare.
# For category 0/1, require at least this many occurrences.
MIN_COUNT_FOR_CATEGORY_0_OR_1 = 2
KEEP_ALL_CATEGORY_2 = True

# If the same compact FEN gets different labels from different full positions,
# choose one of: "majority", "drop", or "keep".
# Recommended: "majority" for ML dataset creation.
CONFLICT_POLICY = "majority"

# Final safety step before saving. This guarantees each side-specific output file
# has no duplicated FEN strings. If duplicates remain after filtering/synthetic
# augmentation, exact duplicate categories are summed first, then label conflicts
# are resolved by the trim selection count, occurrence count, and real-vs-synthetic
# priority.
DEDUPLICATE_FINAL_FENS = True


# =============================================================================
# Compact-FEN settings
# =============================================================================

# For rook-on-open-file labels, selected-side rooks and pawns are needed.
# Default compact FEN keeps only selected-side rooks and selected-side pawns.
# This matches ROOK_FILE_DEFINITION="own_open", which ignores opponent pawns.
# If you switch ROOK_FILE_DEFINITION to "true_open", set KEEP_OPPONENT_PAWNS=True
# so the model input contains the opponent-pawn information used by the label.
KEEP_SELECTED_SIDE_KING = False
KEEP_SELECTED_SIDE_PAWNS = True
KEEP_SELECTED_SIDE_ROOKS = True
KEEP_SELECTED_SIDE_NON_ROOK_PIECES = False

KEEP_OPPONENT_KING = False
KEEP_OPPONENT_PAWNS = False
KEEP_OPPONENT_PIECES = False

# Board-only compact FENs never include castling rights, side to move, en-passant,
# or clocks. This setting is here to make the policy explicit and consistent
# with the other builders.
KEEP_CASTLING_RIGHTS = False


# =============================================================================
# Rook-on-open-file definition settings
# =============================================================================

# Definition options:
#   "own_open"  : selected-side rook file has no selected-side pawns.
#                 This matches the default compact FEN: selected rooks + own pawns.
#   "true_open" : selected-side rook file has no white pawns and no black pawns.
#                 If you use this, set KEEP_OPPONENT_PAWNS=True.
ROOK_FILE_DEFINITION = "own_open"

# Strict definition, when ROOK_FILE_DEFINITION="true_open":
#     true open file = no white pawns and no black pawns on the rook's file.
# If set True, a rook on a semi-open file also counts:
#     semi-open for selected side = no selected-side pawns on the file, but at
#     least one opponent pawn on the file.
# For a pure "rook on open file" dataset, keep this False.
COUNT_SEMI_OPEN_FILES_AS_OPEN = False

# Optional positional filters. Defaults keep the definition simple.
# If True, a rook must not be blocked immediately in front by any piece.
# For white, "front" means one rank higher; for black, one rank lower.
REQUIRE_ONE_EMPTY_FORWARD_SQUARE = False

# If True, rooks on a/h files count only when they are truly open. This is
# already true under the strict definition, but the setting is useful if you
# later enable semi-open files and want to avoid over-counting edge files.
DISCOURAGE_SEMI_OPEN_EDGE_FILES = True


# =============================================================================
# Synthetic augmentation settings
# =============================================================================

ENABLE_SYNTHETIC_AUGMENTATION = True
SYNTHETIC_MIN_CATEGORY_FRACTION = 0.10

# Balance by unique rows or by the sum of the count column.
# For most ML pipelines that read one CSV row as one training sample, use "rows".
# If the downstream pipeline expands rows by count, use "occurrences".
SYNTHETIC_BALANCE_BASIS = "rows"  # choose: "rows" or "occurrences"

# Safety cap so augmentation does not explode when one class is extremely rare.
SYNTHETIC_MAX_NEW_PER_SIDE_CATEGORY = 5_000
SYNTHETIC_RANDOM_SEED = 42
SYNTHETIC_COUNT_VALUE = 1

# Safe mirror augmentation is tried first. Random mutation is used only if mirror
# samples are not enough to reach the threshold.
SYNTHETIC_USE_FILE_MIRROR = True
SYNTHETIC_USE_RANDOM_MUTATION = True

# If one side has too few or zero samples for a category, use samples from
# the opposite side's same category as templates.
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC = True
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR = True
SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE = 80

# Keep a flag in the output so synthetic rows can be inspected or filtered later.
# Set False if downstream code expects exactly side, fen, category, count.
ADD_SYNTHETIC_FLAG_COLUMN = True


# =============================================================================
# Real-row trimming / capping settings
# =============================================================================

# Cap real PGN-derived rows per side/category before synthetic augmentation.
# Example with default settings:
#     white category 0 <= 80,000 rows before synthetics
#     white category 1 <= 80,000 rows before synthetics
#     white category 2 <= 80,000 rows before synthetics
# and the same for black.
CAP_REAL_ROWS_PER_SIDE_CATEGORY: Optional[int] = 80_000
CAP_REAL_ROWS_RANDOM_SEED = 42

# Choose: "bucketed_diversity" or "random".
# bucketed_diversity keeps more structural variety than pure random sampling.
TRIM_REAL_ROWS_METHOD = "bucketed_diversity"

# Track how many distinct raw board FENs collapse into each simplified FEN.
# This is different from count:
#     count         = total PGN position occurrences
#     raw_fen_count = number of unique full-board piece placements before simplification
# The trimming strategy uses raw_fen_count by default, so when a category is too
# large, rows representing more raw positions are prioritized.
TRACK_RAW_FEN_COUNT_FOR_SELECTION = True
RAW_FEN_COUNT_MODE = "board_fen"  # choose: "board_fen" or "full_fen"
RAW_FEN_COUNT_STORE_HASHES = True
RAW_FEN_HASH_DIGEST_SIZE = 8

# For bucketed trimming, keep the rows with the highest selection count in each
# structure bucket first, then fill the remaining quota with weighted random rows
# from the remaining pool.
# "raw_fen_count" is recommended because it ranks each simplified FEN by how many
# different raw FENs collapsed into it, not only by repeated PGN occurrences.
SMART_TRIM_SELECTION_COUNT_COLUMN = "raw_fen_count"  # fallback to "count" if missing
SMART_TRIM_RANDOM_WEIGHTED_BY_SELECTION_COUNT = True
SMART_TRIM_KEEP_TOP_COUNT_PER_BUCKET = 3
SMART_TRIM_INCLUDE_ROOK_RANK_BANDS = True
SMART_TRIM_INCLUDE_PAWN_RANK_BANDS = True

# Safety check after synthetic augmentation and final deduplication. This should
# usually remove zero rows if the pre-synthetic cap ran correctly, but it makes
# the final CSV obey the same 80k side/category maximum.
ENFORCE_FINAL_ROW_CAP_PER_SIDE_CATEGORY = True


# =============================================================================
# Basic helpers
# =============================================================================

def color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def selected_colors(side: str) -> List[chess.Color]:
    side = side.lower().strip()
    if side == "white":
        return [chess.WHITE]
    if side == "black":
        return [chess.BLACK]
    if side == "both":
        return [chess.WHITE, chess.BLACK]
    raise ValueError("SIDE_TO_ANALYZE must be 'white', 'black', or 'both'.")


def opposite_color(color: chess.Color) -> chess.Color:
    return chess.BLACK if color == chess.WHITE else chess.WHITE


def opposite_side_name(side: str) -> str:
    side_clean = side.lower().strip()
    if side_clean == "white":
        return "black"
    if side_clean == "black":
        return "white"
    raise ValueError("side must be 'white' or 'black'.")


def square_file_name(file_idx: int) -> str:
    return chr(ord("a") + file_idx)


# =============================================================================
# Rook-on-open-file feature logic
# =============================================================================

def pawns_on_file(board: chess.Board, file_idx: int, color: Optional[chess.Color] = None) -> List[chess.Square]:
    """Return pawn squares on one file. Optionally filter by color."""
    result: List[chess.Square] = []

    for rank_idx in range(8):
        square = chess.square(file_idx, rank_idx)
        piece = board.piece_at(square)
        if piece is None or piece.piece_type != chess.PAWN:
            continue
        if color is not None and piece.color != color:
            continue
        result.append(square)

    return result


def file_status_for_side(board: chess.Board, file_idx: int, color: chess.Color) -> Dict[str, object]:
    """Classify a file from the selected side's perspective."""
    opponent = opposite_color(color)
    own_pawns = pawns_on_file(board, file_idx, color)
    opponent_pawns = pawns_on_file(board, file_idx, opponent)
    all_pawns = own_pawns + opponent_pawns

    is_open = len(all_pawns) == 0
    is_semi_open_for_side = len(own_pawns) == 0 and len(opponent_pawns) > 0
    is_closed_or_blocked_by_own_pawn = len(own_pawns) > 0

    return {
        "file": square_file_name(file_idx),
        "file_idx": file_idx,
        "own_pawns": own_pawns,
        "opponent_pawns": opponent_pawns,
        "all_pawns": all_pawns,
        "is_open": is_open,
        "is_semi_open_for_side": is_semi_open_for_side,
        "is_closed_or_blocked_by_own_pawn": is_closed_or_blocked_by_own_pawn,
    }


def has_one_empty_forward_square(board: chess.Board, rook_square: chess.Square, color: chess.Color) -> bool:
    """Optional filter: require one empty square in front of the rook."""
    file_idx = chess.square_file(rook_square)
    rank_idx = chess.square_rank(rook_square)
    next_rank = rank_idx + 1 if color == chess.WHITE else rank_idx - 1

    if next_rank < 0 or next_rank > 7:
        return False

    next_square = chess.square(file_idx, next_rank)
    return board.piece_at(next_square) is None


def rook_counts_as_open_file_rook(board: chess.Board, rook_square: chess.Square, color: chess.Color) -> Tuple[bool, Dict[str, object]]:
    """
    Return whether one selected-side rook counts for the feature.

    Default rule, ROOK_FILE_DEFINITION = "own_open":
        The rook counts if its file has no selected-side pawns.
        Opponent pawns are intentionally ignored so the label matches the
        compact FEN when KEEP_OPPONENT_PAWNS=False.

    Optional strict rule, ROOK_FILE_DEFINITION = "true_open":
        The rook counts only if its file has no white pawns and no black pawns.
        For this rule, KEEP_OPPONENT_PAWNS=True is recommended.
    """
    file_idx = chess.square_file(rook_square)
    status = file_status_for_side(board, file_idx, color)

    definition = ROOK_FILE_DEFINITION.lower().strip()
    reason = "not_open"
    counts = False

    if definition == "own_open":
        # Own-open/semi-open from the selected side's perspective:
        # no selected-side pawn on this file. Opponent pawns are ignored.
        if len(status["own_pawns"]) == 0:
            counts = True
            reason = "own_open_file"
        else:
            counts = False
            reason = "own_pawn_on_file"

    elif definition == "true_open":
        # Strict open file: no pawns from either side on this file.
        if bool(status["is_open"]):
            counts = True
            reason = "true_open_file"
        elif COUNT_SEMI_OPEN_FILES_AS_OPEN and bool(status["is_semi_open_for_side"]):
            edge_file = file_idx in {0, 7}
            if edge_file and DISCOURAGE_SEMI_OPEN_EDGE_FILES:
                counts = False
                reason = "semi_open_edge_file_ignored"
            else:
                counts = True
                reason = "semi_open_file"
    else:
        raise ValueError("ROOK_FILE_DEFINITION must be 'own_open' or 'true_open'.")

    if counts and REQUIRE_ONE_EMPTY_FORWARD_SQUARE:
        if not has_one_empty_forward_square(board, rook_square, color):
            counts = False
            reason = "no_empty_forward_square"

    detail = {
        "square": chess.square_name(rook_square),
        "file": square_file_name(file_idx),
        "counts": counts,
        "reason": reason,
        **status,
    }
    return counts, detail

def categorize_rooks_on_open_files(board: chess.Board, color: chess.Color) -> Tuple[int, List[chess.Square], List[Dict[str, object]]]:
    """
    Return rook-on-open-file category for one side.

    Returns:
        category          : 0, 1, or 2
        good_rook_squares : selected-side rook squares that satisfy the rule
        per_rook_details  : inspection/debug dictionaries
    """
    good_rook_squares: List[chess.Square] = []
    details: List[Dict[str, object]] = []

    for rook_square in board.pieces(chess.ROOK, color):
        counts, detail = rook_counts_as_open_file_rook(board, rook_square, color)
        details.append(detail)
        if counts:
            good_rook_squares.append(rook_square)

    return min(len(good_rook_squares), 2), good_rook_squares, details


# =============================================================================
# Compact FEN generation
# =============================================================================

def relevant_rook_open_file_squares(board: chess.Board, color: chess.Color) -> Set[chess.Square]:
    """
    Select occupied squares preserved in the compact FEN.

    Default ML/inference simplification:
        - keep selected-side rooks
        - keep selected-side pawns
        - remove opponent pawns and all other pieces

    This matches ROOK_FILE_DEFINITION = "own_open", where the label ignores
    opponent pawns. If you switch ROOK_FILE_DEFINITION to "true_open", set
    KEEP_OPPONENT_PAWNS = True so the compact FEN contains the same pawn
    information used by the label.
    """
    keep_squares: Set[chess.Square] = set()
    opponent = opposite_color(color)

    if KEEP_SELECTED_SIDE_KING:
        keep_squares.update(board.pieces(chess.KING, color))

    if KEEP_SELECTED_SIDE_PAWNS:
        keep_squares.update(board.pieces(chess.PAWN, color))

    if KEEP_SELECTED_SIDE_ROOKS:
        keep_squares.update(board.pieces(chess.ROOK, color))

    if KEEP_SELECTED_SIDE_NON_ROOK_PIECES:
        for piece_type in [chess.QUEEN, chess.BISHOP, chess.KNIGHT]:
            keep_squares.update(board.pieces(piece_type, color))

    if KEEP_OPPONENT_KING:
        keep_squares.update(board.pieces(chess.KING, opponent))

    if KEEP_OPPONENT_PAWNS:
        keep_squares.update(board.pieces(chess.PAWN, opponent))

    if KEEP_OPPONENT_PIECES:
        for piece_type in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
            keep_squares.update(board.pieces(piece_type, opponent))

    return keep_squares


def compact_board_fen_for_rook_open_file(board: chess.Board, color: chess.Color) -> str:
    """
    Create board-only compact FEN for the selected side's rook-open-file feature.

    This is not a full legal FEN. It is a compact feature FEN for ML/data work.
    It intentionally omits turn, castling rights, en-passant, and clocks.
    """
    keep_squares = relevant_rook_open_file_squares(board, color)
    ranks: List[str] = []

    for rank_idx in range(7, -1, -1):
        empty_count = 0
        rank_text = ""

        for file_idx in range(8):
            square = chess.square(file_idx, rank_idx)
            piece = board.piece_at(square)

            if piece is not None and square in keep_squares:
                if empty_count:
                    rank_text += str(empty_count)
                    empty_count = 0
                rank_text += piece.symbol()
            else:
                empty_count += 1

        if empty_count:
            rank_text += str(empty_count)

        ranks.append(rank_text or "8")

    return "/".join(ranks)


def board_from_fen_or_board_fen(fen: str) -> chess.Board:
    """Accept either a full FEN or a board-only FEN."""
    fen_clean = fen.strip()

    try:
        return chess.Board(fen_clean)
    except ValueError:
        board = chess.Board(None)
        board.set_board_fen(fen_clean.split()[0])
        return board


def simplify_fen_for_rook_open_file_model(fen: str, side: str) -> str:
    """
    Simplify any full FEN with the same rule used for dataset generation.

    Use this before feeding a new position into the trained model.

    Args:
        fen:  A full legal FEN, or a board-only FEN accepted by python-chess.
        side: "white" or "black". Do not use "both" for a single model input.

    Returns:
        Board-only compact FEN containing the configured selected-side and
        opponent pieces. By default this means selected-side rooks and
        selected-side pawns only.
    """
    side_clean = side.lower().strip()
    if side_clean not in {"white", "black"}:
        raise ValueError("side must be 'white' or 'black' for inference simplification.")

    color = chess.WHITE if side_clean == "white" else chess.BLACK
    board = board_from_fen_or_board_fen(fen)
    return compact_board_fen_for_rook_open_file(board, color)


# =============================================================================
# PGN processing and DataFrame creation
# =============================================================================

RawFenSetMap = Dict[Tuple[str, str, int], Set[Hashable]]


def raw_fen_identifier_for_count(board: chess.Board) -> Hashable:
    """
    Return the raw-position identifier used to count how many raw FENs map to
    one simplified FEN.

    RAW_FEN_COUNT_MODE options:
        "board_fen": uses piece placement only, before simplification. This is
                     usually best for ML feature builders because turn,
                     castling, en-passant, and clocks are not model inputs.
        "full_fen" : uses the full python-chess FEN, including side to move,
                     castling rights, en-passant, and clocks.

    By default the raw FEN text is stored as a short stable hash to reduce RAM.
    """
    mode = RAW_FEN_COUNT_MODE.lower().strip()
    if mode == "board_fen":
        raw_text = board.board_fen()
    elif mode == "full_fen":
        raw_text = board.fen()
    else:
        raise ValueError('RAW_FEN_COUNT_MODE must be "board_fen" or "full_fen".')

    if RAW_FEN_COUNT_STORE_HASHES:
        return hashlib.blake2b(
            raw_text.encode("utf-8"),
            digest_size=int(RAW_FEN_HASH_DIGEST_SIZE),
        ).digest()

    return raw_text


def add_board_position_to_counter(
    counter: Counter,
    raw_fen_sets: RawFenSetMap,
    board: chess.Board,
    colors: Sequence[chess.Color],
) -> None:
    """Add one board position for each selected side."""
    raw_fen_id = raw_fen_identifier_for_count(board) if TRACK_RAW_FEN_COUNT_FOR_SELECTION else None

    for color in colors:
        category, _, _ = categorize_rooks_on_open_files(board, color)
        compact_fen = compact_board_fen_for_rook_open_file(board, color)
        key = (color_name(color), compact_fen, category)
        counter[key] += 1

        if TRACK_RAW_FEN_COUNT_FOR_SELECTION:
            raw_fen_sets.setdefault(key, set()).add(raw_fen_id)


def process_pgn_files(pgn_files: Iterable[Path], colors: Sequence[chess.Color]) -> Tuple[Counter, RawFenSetMap]:
    """Read PGN files and count compact FEN/category rows."""
    counter: Counter = Counter()
    raw_fen_sets: RawFenSetMap = {}
    total_games = 0
    total_positions = 0

    for pgn_file_path in pgn_files:
        if not pgn_file_path.exists():
            print(f"WARNING: file not found, skipped: {pgn_file_path}")
            continue

        games_in_file = 0
        positions_in_file = 0

        with pgn_file_path.open("r", encoding="utf-8", errors="replace") as pgn_file:
            while True:
                if MAX_GAMES_PER_FILE is not None and games_in_file >= MAX_GAMES_PER_FILE:
                    break

                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break

                board = game.board()
                games_in_file += 1
                total_games += 1

                if INCLUDE_INITIAL_POSITION:
                    add_board_position_to_counter(counter, raw_fen_sets, board, colors)
                    positions_in_file += 1
                    total_positions += 1

                for move in game.mainline_moves():
                    board.push(move)
                    add_board_position_to_counter(counter, raw_fen_sets, board, colors)
                    positions_in_file += 1
                    total_positions += 1

        print(
            f"Finished {pgn_file_path} | "
            f"games={games_in_file:,}, board_positions={positions_in_file:,}"
        )

    print(f"\nRaw read complete: games={total_games:,}, board_positions={total_positions:,}")
    return counter, raw_fen_sets


def counter_to_dataframe(counter: Counter, raw_fen_sets: Optional[RawFenSetMap] = None) -> pd.DataFrame:
    rows = []

    for (side, fen, category), count in counter.items():
        key = (side, fen, category)
        raw_fen_count = len(raw_fen_sets.get(key, set())) if raw_fen_sets is not None else int(count)
        rows.append({
            "side": side,
            "fen": fen,
            "category": category,
            "count": count,
            "raw_fen_count": raw_fen_count,
        })

    if not rows:
        return pd.DataFrame(columns=["side", "fen", "category", "count", "raw_fen_count"])

    return pd.DataFrame(rows)


def get_selection_count_column(df: pd.DataFrame) -> str:
    """Return the column used to rank/sample rows during trimming."""
    preferred = SMART_TRIM_SELECTION_COUNT_COLUMN.strip()
    if preferred in df.columns:
        return preferred
    if "count" in df.columns:
        return "count"
    raise ValueError("No usable selection count column found.")


def sample_weights_from_selection_count(df: pd.DataFrame, selection_column: str) -> Optional[pd.Series]:
    """Return positive sampling weights, or None if weights are unusable."""
    if not SMART_TRIM_RANDOM_WEIGHTED_BY_SELECTION_COUNT:
        return None

    weights = pd.to_numeric(df[selection_column], errors="coerce").fillna(0).clip(lower=0)
    if float(weights.sum()) <= 0:
        return None
    return weights


def resolve_label_conflicts(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Resolve cases where the same side+compact FEN has multiple labels.

    This can happen if the compact FEN omits something that affects the label.
    With CONFLICT_POLICY="majority", the winning label is chosen using the same
    selection metric used for trimming. By default this means raw_fen_count wins
    first, then occurrence count wins, then the smaller category is used as a
    final stable tie-breaker.
    """
    if df.empty:
        return df, 0

    label_counts = df.groupby(["side", "fen"])["category"].nunique().reset_index(name="n_labels")
    conflict_keys = label_counts[label_counts["n_labels"] > 1][["side", "fen"]]
    num_conflicts = len(conflict_keys)

    if num_conflicts == 0 or CONFLICT_POLICY == "keep":
        return df, num_conflicts

    if CONFLICT_POLICY == "drop":
        conflict_keys = conflict_keys.assign(_conflict=True)
        df2 = df.merge(conflict_keys, on=["side", "fen"], how="left")
        df2 = df2[df2["_conflict"].isna()].drop(columns=["_conflict"])
        return df2, num_conflicts

    if CONFLICT_POLICY == "majority":
        selection_column = get_selection_count_column(df)
        sort_columns = ["side", "fen", selection_column, "count", "category"]
        ascending = [True, True, False, False, True]
        df2 = df.sort_values(by=sort_columns, ascending=ascending)
        df2 = df2.drop_duplicates(subset=["side", "fen"], keep="first")
        return df2.reset_index(drop=True), num_conflicts

    raise ValueError("CONFLICT_POLICY must be 'majority', 'drop', or 'keep'.")


def filter_output_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Apply final occurrence-frequency filtering."""
    if df.empty:
        return df

    if KEEP_ALL_CATEGORY_2:
        keep_mask = (df["category"] == 2) | (df["count"] >= MIN_COUNT_FOR_CATEGORY_0_OR_1)
    else:
        keep_mask = df["count"] >= MIN_COUNT_FOR_CATEGORY_0_OR_1

    return df[keep_mask].copy()


# =============================================================================
# Real-row trimming before synthetic augmentation
# =============================================================================

def rank_band(square: chess.Square) -> int:
    """Coarse rank band used for structural diversity buckets."""
    rank_idx = chess.square_rank(square)
    if rank_idx <= 1:
        return 0
    if rank_idx <= 3:
        return 1
    if rank_idx <= 5:
        return 2
    return 3


def target_file_mask_for_board(board: chess.Board, color: chess.Color) -> Tuple[int, ...]:
    """Return files that satisfy the current rook-file definition."""
    definition = ROOK_FILE_DEFINITION.lower().strip()
    target_files: List[int] = []

    for file_idx in range(8):
        status = file_status_for_side(board, file_idx, color)
        if definition == "own_open":
            if len(status["own_pawns"]) == 0:
                target_files.append(file_idx)
        elif definition == "true_open":
            if bool(status["is_open"]):
                target_files.append(file_idx)
            elif COUNT_SEMI_OPEN_FILES_AS_OPEN and bool(status["is_semi_open_for_side"]):
                if not (file_idx in {0, 7} and DISCOURAGE_SEMI_OPEN_EDGE_FILES):
                    target_files.append(file_idx)
        else:
            raise ValueError("ROOK_FILE_DEFINITION must be 'own_open' or 'true_open'.")

    return tuple(target_files)


def distance_to_nearest_file(file_idx: int, target_files: Sequence[int]) -> int:
    if not target_files:
        return 8
    return min(abs(file_idx - target_file) for target_file in target_files)


def rook_open_file_structure_signature(fen: str, side: str) -> Tuple[object, ...]:
    """
    Build a coarse structure bucket for smart trimming.

    This intentionally groups many exact FENs together while preserving the
    important structure for this feature: rook files/rank bands, own pawn files,
    own-open/true-open file mask, and distance from each rook to a target file.
    """
    color = chess.WHITE if side == "white" else chess.BLACK
    opponent = opposite_color(color)
    board = compact_board_from_fen(fen)

    rook_squares = sorted(board.pieces(chess.ROOK, color))
    own_pawn_squares = sorted(board.pieces(chess.PAWN, color))
    opponent_pawn_squares = sorted(board.pieces(chess.PAWN, opponent))

    rook_files = tuple(sorted(chess.square_file(square) for square in rook_squares))
    target_files = target_file_mask_for_board(board, color)
    rook_distances = tuple(
        sorted(distance_to_nearest_file(chess.square_file(square), target_files) for square in rook_squares)
    )

    own_pawn_file_counts = tuple(
        sum(1 for square in own_pawn_squares if chess.square_file(square) == file_idx)
        for file_idx in range(8)
    )

    opponent_pawn_file_counts = tuple(
        sum(1 for square in opponent_pawn_squares if chess.square_file(square) == file_idx)
        for file_idx in range(8)
    )

    parts: List[object] = [
        rook_files,
        target_files,
        own_pawn_file_counts,
        opponent_pawn_file_counts,
        rook_distances,
    ]

    if SMART_TRIM_INCLUDE_ROOK_RANK_BANDS:
        parts.append(tuple(sorted((chess.square_file(square), rank_band(square)) for square in rook_squares)))

    if SMART_TRIM_INCLUDE_PAWN_RANK_BANDS:
        parts.append(tuple(sorted((chess.square_file(square), rank_band(square)) for square in own_pawn_squares)))
        if KEEP_OPPONENT_PAWNS:
            parts.append(tuple(sorted((chess.square_file(square), rank_band(square)) for square in opponent_pawn_squares)))

    return tuple(parts)


def random_state_for_group(side: str, category: int, extra: int = 0) -> int:
    side_offset = 0 if side == "white" else 10_000
    return CAP_REAL_ROWS_RANDOM_SEED + side_offset + 100 * int(category) + extra


def random_trim_group(group_df: pd.DataFrame, cap: int, side: str, category: int) -> pd.DataFrame:
    """Randomly trim a group, optionally weighted by the selection count column."""
    if len(group_df) <= cap:
        return group_df.copy()

    selection_column = get_selection_count_column(group_df)
    weights = sample_weights_from_selection_count(group_df, selection_column)
    return group_df.sample(
        n=cap,
        random_state=random_state_for_group(side, category),
        weights=weights,
    ).copy()


def bucketed_diversity_trim_group(group_df: pd.DataFrame, cap: int, side: str, category: int) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Trim one side/category group while preserving structural variety.

    Step 1: assign a structure bucket to each exact simplified FEN.
    Step 2: keep top rows per bucket using SMART_TRIM_SELECTION_COUNT_COLUMN.
            By default this is raw_fen_count, i.e. the number of distinct raw
            FENs that collapsed into each simplified FEN.
    Step 3: if still below cap, randomly fill from the remaining rows, weighted
            by the same selection count column when enabled.
    """
    selection_column = get_selection_count_column(group_df)

    if len(group_df) <= cap:
        return group_df.copy(), {
            "selection_count_column": selection_column,
            "bucket_count": int(group_df["fen"].nunique()),
            "top_kept_rows": int(len(group_df)),
            "random_kept_rows": 0,
        }

    work = group_df.copy()
    work["_bucket"] = work["fen"].map(lambda fen: rook_open_file_structure_signature(fen, side))
    bucket_count = int(work["_bucket"].nunique())

    top_n = max(1, int(SMART_TRIM_KEEP_TOP_COUNT_PER_BUCKET))
    top_rows = (
        work.sort_values(
            ["_bucket", selection_column, "count", "fen"],
            ascending=[True, False, False, True],
        )
        .groupby("_bucket", group_keys=False)
        .head(top_n)
    )

    # If even the top-per-bucket pool is larger than the cap, sample from it.
    if len(top_rows) >= cap:
        weights = sample_weights_from_selection_count(top_rows, selection_column)
        kept = top_rows.sample(
            n=cap,
            random_state=random_state_for_group(side, category, extra=1),
            weights=weights,
        ).copy()
        kept = kept.drop(columns=["_bucket"])
        return kept, {
            "selection_count_column": selection_column,
            "bucket_count": bucket_count,
            "top_kept_rows": int(len(kept)),
            "random_kept_rows": 0,
        }

    kept_indices = set(top_rows.index)
    remaining_quota = cap - len(top_rows)
    remaining_pool = work.drop(index=list(kept_indices))

    if remaining_quota > 0 and not remaining_pool.empty:
        weights = sample_weights_from_selection_count(remaining_pool, selection_column)
        random_rows = remaining_pool.sample(
            n=min(remaining_quota, len(remaining_pool)),
            random_state=random_state_for_group(side, category, extra=2),
            weights=weights,
        )
        kept = pd.concat([top_rows, random_rows], ignore_index=False)
        random_kept = len(random_rows)
    else:
        kept = top_rows
        random_kept = 0

    kept = kept.drop(columns=["_bucket"]).copy()
    return kept, {
        "selection_count_column": selection_column,
        "bucket_count": bucket_count,
        "top_kept_rows": int(len(top_rows)),
        "random_kept_rows": int(random_kept),
    }


def cap_rows_by_side_category(
    df: pd.DataFrame,
    cap: Optional[int],
    method: str,
    report_stage: str,
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Apply a row cap separately to each side/category group."""
    report: List[Dict[str, object]] = []

    if df.empty or cap is None or cap <= 0:
        return df.copy(), report

    method_clean = method.lower().strip()
    kept_groups: List[pd.DataFrame] = []

    for (side, category), group_df in df.groupby(["side", "category"], sort=True):
        before_rows = int(len(group_df))

        if before_rows <= cap:
            kept = group_df.copy()
            extra_report = {"selection_count_column": get_selection_count_column(group_df), "bucket_count": 0, "top_kept_rows": 0, "random_kept_rows": 0}
        elif method_clean == "random":
            kept = random_trim_group(group_df, cap, side, int(category))
            extra_report = {"selection_count_column": get_selection_count_column(group_df), "bucket_count": 0, "top_kept_rows": 0, "random_kept_rows": int(len(kept))}
        elif method_clean == "bucketed_diversity":
            kept, extra_report = bucketed_diversity_trim_group(group_df, cap, side, int(category))
        else:
            raise ValueError("TRIM_REAL_ROWS_METHOD must be 'bucketed_diversity' or 'random'.")

        kept_groups.append(kept)
        after_rows = int(len(kept))
        report.append({
            "stage": report_stage,
            "side": side,
            "category": int(category),
            "cap": int(cap),
            "before_rows": before_rows,
            "after_rows": after_rows,
            "removed_rows": before_rows - after_rows,
            "trim_method": method_clean if before_rows > cap else "not_needed",
            **extra_report,
        })

    if not kept_groups:
        return df.copy(), report

    capped = pd.concat(kept_groups, ignore_index=True)
    return capped, report


def cap_real_rows_by_side_category(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Cap real PGN-derived rows before synthetic augmentation."""
    return cap_rows_by_side_category(
        df=df,
        cap=CAP_REAL_ROWS_PER_SIDE_CATEGORY,
        method=TRIM_REAL_ROWS_METHOD,
        report_stage="before_synthetic",
    )


def enforce_final_cap_by_side_category(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Optional final safety cap after synthetic augmentation and deduplication."""
    if not ENFORCE_FINAL_ROW_CAP_PER_SIDE_CATEGORY:
        return df.copy(), []
    return cap_rows_by_side_category(
        df=df,
        cap=CAP_REAL_ROWS_PER_SIDE_CATEGORY,
        method=TRIM_REAL_ROWS_METHOD,
        report_stage="final_safety",
    )


# =============================================================================
# Synthetic augmentation for rare categories
# =============================================================================

def compact_board_from_fen(board_fen: str) -> chess.Board:
    """Create a python-chess board from a board-only compact FEN."""
    board = chess.Board(None)
    board.set_board_fen(board_fen)
    return board


def canonical_compact_board(board: chess.Board, selected_color: chess.Color) -> chess.Board:
    """Re-apply the compact-FEN rule to any piece-placement board."""
    compact_fen = compact_board_fen_for_rook_open_file(board, selected_color)
    return compact_board_from_fen(compact_fen)


def clone_piece_board(board: chess.Board) -> chess.Board:
    """Clone only piece placement. Turn/castling/check legality are irrelevant here."""
    clone = chess.Board(None)
    for square, piece in board.piece_map().items():
        clone.set_piece_at(square, chess.Piece(piece.piece_type, piece.color))
    return clone


def file_mirror_square(square: chess.Square) -> chess.Square:
    """Mirror a square left-right: a-file <-> h-file, b-file <-> g-file, etc."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    return chess.square(7 - file_idx, rank_idx)


def file_mirror_board(board: chess.Board) -> chess.Board:
    """
    Mirror a compact board left-right.

    This preserves piece colors and pawn ranks, so open-file status is preserved
    geometrically.
    """
    mirrored = chess.Board(None)
    for square, piece in board.piece_map().items():
        mirrored.set_piece_at(
            file_mirror_square(square),
            chess.Piece(piece.piece_type, piece.color),
        )
    return mirrored


def rank_flip_square(square: chess.Square) -> chess.Square:
    """Flip a square vertically: rank 1 <-> rank 8, rank 2 <-> rank 7, etc."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    return chess.square(file_idx, 7 - rank_idx)


def rank_flip_and_swap_colors_board(board: chess.Board) -> chess.Board:
    """
    Convert a white-side compact pattern into the analogous black-side pattern,
    or a black-side compact pattern into the analogous white-side pattern.

    Rank flip + color swap preserves the side-relative geometry.
    """
    transformed = chess.Board(None)
    for square, piece in board.piece_map().items():
        transformed.set_piece_at(
            rank_flip_square(square),
            chess.Piece(piece.piece_type, opposite_color(piece.color)),
        )
    return transformed


def rook_candidate_destinations(board: chess.Board, square: chess.Square) -> List[chess.Square]:
    """Return empty rook-ray squares on the compact board."""
    destinations: List[chess.Square] = []
    start_file = chess.square_file(square)
    start_rank = chess.square_rank(square)

    for df, dr in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        file_idx = start_file + df
        rank_idx = start_rank + dr

        while 0 <= file_idx <= 7 and 0 <= rank_idx <= 7:
            dest = chess.square(file_idx, rank_idx)
            if board.piece_at(dest) is not None:
                break
            destinations.append(dest)
            file_idx += df
            rank_idx += dr

    return destinations


def pawn_candidate_destinations(board: chess.Board, square: chess.Square) -> List[chess.Square]:
    """
    Return conservative one-square forward/backward pawn shifts.

    These are not meant to reproduce legal game history. They are small local
    perturbations of the pawn structure. The generated FEN is accepted only if
    the rook-open-file label recomputed from the compact board stays unchanged.
    """
    destinations: List[chess.Square] = []
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)

    # Try both directions because a static training position could have arrived
    # from many move orders. Avoid back-rank pawn squares.
    for dr in (-1, 1):
        new_rank = rank_idx + dr
        if not 1 <= new_rank <= 6:
            continue

        dest = chess.square(file_idx, new_rank)
        if board.piece_at(dest) is None:
            destinations.append(dest)

    return destinations


def random_mutated_compact_board(board: chess.Board, selected_color: chess.Color, rng: random.Random) -> Optional[chess.Board]:
    """
    Make one small synthetic mutation of the compact board.

    Allowed mutations:
        - move one selected-side rook along an empty rank/file ray
        - shift one pawn one square forward/backward if empty

    The caller must recompute the label and keep the sample only if the label is
    unchanged. This keeps synthetic labels safer than blind random edits.
    """
    mutated = clone_piece_board(board)
    candidates = list(mutated.piece_map().items())
    rng.shuffle(candidates)

    for square, piece in candidates:
        destinations: List[chess.Square] = []

        if piece.piece_type == chess.ROOK and piece.color == selected_color:
            destinations = rook_candidate_destinations(mutated, square)
        elif piece.piece_type == chess.PAWN:
            destinations = pawn_candidate_destinations(mutated, square)

        if not destinations:
            continue

        dest = rng.choice(destinations)
        mutated.remove_piece_at(square)
        mutated.set_piece_at(dest, chess.Piece(piece.piece_type, piece.color))
        return mutated

    return None


def basis_total(df: pd.DataFrame) -> int:
    """Total class-size basis for augmentation."""
    basis = SYNTHETIC_BALANCE_BASIS.lower().strip()
    if basis == "rows":
        return int(len(df))
    if basis == "occurrences":
        return int(df["count"].sum())
    raise ValueError("SYNTHETIC_BALANCE_BASIS must be 'rows' or 'occurrences'.")


def needed_synthetic_rows(current: int, total: int, threshold: float) -> int:
    """
    Return n such that (current + n) / (total + n) >= threshold.

    Each synthetic row contributes 1 to the basis because count defaults to 1.
    """
    if total <= 0:
        return 0

    if current / total >= threshold:
        return 0

    required = (threshold * total - current) / (1.0 - threshold)
    return max(0, math.ceil(required))


def synthetic_row_from_board(side: str, board: chess.Board, category: int, synthetic_tag: bool = True) -> Dict[str, object]:
    color = chess.WHITE if side == "white" else chess.BLACK
    compact_fen = compact_board_fen_for_rook_open_file(board, color)
    row: Dict[str, object] = {
        "side": side,
        "fen": compact_fen,
        "category": int(category),
        "count": SYNTHETIC_COUNT_VALUE,
        # Synthetic rows do not correspond to raw PGN positions. Keep this as 0
        # so trim selection remains based on real raw-FEN support.
        "raw_fen_count": 0,
    }
    if ADD_SYNTHETIC_FLAG_COLUMN:
        row["synthetic"] = synthetic_tag
    return row


def generate_synthetic_rows_for_category(
    working_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    side: str,
    category: int,
    n_needed: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Generate synthetic rows for one side/category."""
    if n_needed <= 0 or seed_df.empty:
        return []

    color = chess.WHITE if side == "white" else chess.BLACK
    existing_fens = set(working_df.loc[working_df["side"] == side, "fen"])
    new_rows: List[Dict[str, object]] = []

    def maybe_add_board(candidate_board: chess.Board) -> bool:
        candidate_board = canonical_compact_board(candidate_board, color)
        compact_fen = candidate_board.board_fen()
        if compact_fen in existing_fens:
            return False

        recomputed_category, _, _ = categorize_rooks_on_open_files(candidate_board, color)
        if recomputed_category != category:
            return False

        existing_fens.add(compact_fen)
        new_rows.append(synthetic_row_from_board(side, candidate_board, category))
        return True

    # 1) Safest augmentation: left-right mirror.
    if SYNTHETIC_USE_FILE_MIRROR:
        for fen in seed_df["fen"].tolist():
            if len(new_rows) >= n_needed:
                break

            try:
                board = compact_board_from_fen(fen)
                maybe_add_board(file_mirror_board(board))
            except ValueError:
                continue

    # 2) Optional small random perturbations, accepted only if label is stable.
    if SYNTHETIC_USE_RANDOM_MUTATION and len(new_rows) < n_needed:
        seed_fens = seed_df["fen"].tolist()
        max_attempts = max(
            1,
            (n_needed - len(new_rows)) * SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE,
        )
        attempts = 0

        while len(new_rows) < n_needed and attempts < max_attempts:
            attempts += 1
            fen = rng.choice(seed_fens)

            try:
                board = compact_board_from_fen(fen)
            except ValueError:
                continue

            # Use one to three tiny edits, then keep only if the label remains.
            mutated = board
            for _ in range(rng.randint(1, 3)):
                next_board = random_mutated_compact_board(mutated, color, rng)
                if next_board is None:
                    break
                mutated = next_board

            maybe_add_board(mutated)

    return new_rows


def generate_opposite_side_mimic_rows_for_category(
    working_df: pd.DataFrame,
    opposite_seed_df: pd.DataFrame,
    target_side: str,
    category: int,
    n_needed: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Generate target-side samples by mimicking the opposite side's same category."""
    if n_needed <= 0 or opposite_seed_df.empty:
        return []

    target_color = chess.WHITE if target_side == "white" else chess.BLACK
    existing_fens = set(working_df.loc[working_df["side"] == target_side, "fen"])
    new_rows: List[Dict[str, object]] = []

    def maybe_add_board(candidate_board: chess.Board) -> bool:
        candidate_board = canonical_compact_board(candidate_board, target_color)
        compact_fen = candidate_board.board_fen()
        if compact_fen in existing_fens:
            return False

        recomputed_category, _, _ = categorize_rooks_on_open_files(candidate_board, target_color)
        if recomputed_category != category:
            return False

        existing_fens.add(compact_fen)
        new_rows.append(synthetic_row_from_board(target_side, candidate_board, category))
        return True

    transformed_boards: List[chess.Board] = []

    # 1) Deterministic cross-side transformation.
    for fen in opposite_seed_df["fen"].tolist():
        if len(new_rows) >= n_needed:
            break

        try:
            opposite_board = compact_board_from_fen(fen)
        except ValueError:
            continue

        transformed = rank_flip_and_swap_colors_board(opposite_board)
        transformed_boards.append(transformed)
        maybe_add_board(transformed)

        if len(new_rows) >= n_needed:
            break

        if SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR:
            maybe_add_board(file_mirror_board(transformed))

    # 2) Optional tiny mutations of the transformed opposite-side templates.
    if SYNTHETIC_USE_RANDOM_MUTATION and len(new_rows) < n_needed and transformed_boards:
        max_attempts = max(
            1,
            (n_needed - len(new_rows)) * SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE,
        )
        attempts = 0

        while len(new_rows) < n_needed and attempts < max_attempts:
            attempts += 1
            board = rng.choice(transformed_boards)

            mutated = board
            for _ in range(rng.randint(1, 3)):
                next_board = random_mutated_compact_board(mutated, target_color, rng)
                if next_board is None:
                    break
                mutated = next_board

            maybe_add_board(mutated)

    return new_rows


def add_synthetic_samples_for_rare_categories(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """
    Add synthetic rows when a side/category is below the configured threshold.

    The threshold is checked separately for white and black so one side does not
    hide imbalance in the other side.
    """
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_SYNTHETIC_AUGMENTATION:
        return df, report

    if not 0 < SYNTHETIC_MIN_CATEGORY_FRACTION < 1:
        raise ValueError("SYNTHETIC_MIN_CATEGORY_FRACTION must be between 0 and 1.")

    rng = random.Random(SYNTHETIC_RANDOM_SEED)
    working_df = df.copy()

    if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" not in working_df.columns:
        working_df["synthetic"] = False

    for side in sorted(working_df["side"].unique()):
        for category in [0, 1, 2]:
            side_df = working_df[working_df["side"] == side]
            category_df = side_df[side_df["category"] == category]

            total = basis_total(side_df)
            current = basis_total(category_df) if not category_df.empty else 0
            before_fraction = current / total if total else 0.0
            n_needed = needed_synthetic_rows(current, total, SYNTHETIC_MIN_CATEGORY_FRACTION)
            n_needed = min(n_needed, SYNTHETIC_MAX_NEW_PER_SIDE_CATEGORY)

            if n_needed <= 0:
                report.append({
                    "side": side,
                    "category": category,
                    "before_fraction": before_fraction,
                    "needed": 0,
                    "generated": 0,
                    "generated_same_side": 0,
                    "generated_opposite_mimic": 0,
                    "note": "already above threshold",
                })
                continue

            new_rows: List[Dict[str, object]] = []
            generated_same_side = 0
            generated_opposite_mimic = 0

            # First use same-side seeds if available.
            if not category_df.empty:
                same_side_rows = generate_synthetic_rows_for_category(
                    working_df=working_df,
                    seed_df=category_df,
                    side=side,
                    category=category,
                    n_needed=n_needed,
                    rng=rng,
                )
                new_rows.extend(same_side_rows)
                generated_same_side = len(same_side_rows)

                if same_side_rows:
                    working_df = pd.concat([working_df, pd.DataFrame(same_side_rows)], ignore_index=True)

            # If same-side seeds are missing or not enough, mimic the opposite side.
            if (
                SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC
                and len(new_rows) < n_needed
                and {"white", "black"}.issubset(set(working_df["side"].unique()))
            ):
                other_side = opposite_side_name(side)
                opposite_seed_df = working_df[
                    (working_df["side"] == other_side)
                    & (working_df["category"] == category)
                ]

                mimic_rows = generate_opposite_side_mimic_rows_for_category(
                    working_df=working_df,
                    opposite_seed_df=opposite_seed_df,
                    target_side=side,
                    category=category,
                    n_needed=n_needed - len(new_rows),
                    rng=rng,
                )
                new_rows.extend(mimic_rows)
                generated_opposite_mimic = len(mimic_rows)

                if mimic_rows:
                    working_df = pd.concat([working_df, pd.DataFrame(mimic_rows)], ignore_index=True)

            if category_df.empty and generated_opposite_mimic == 0:
                note = "partial: no same-side seeds and no usable opposite-side mimic seeds"
            elif len(new_rows) >= n_needed:
                note = "ok"
            elif generated_opposite_mimic > 0:
                note = "partial: opposite-side mimic helped but could not safely generate enough rows"
            else:
                note = "partial: could not safely generate enough rows"

            report.append({
                "side": side,
                "category": category,
                "before_fraction": before_fraction,
                "needed": n_needed,
                "generated": len(new_rows),
                "generated_same_side": generated_same_side,
                "generated_opposite_mimic": generated_opposite_mimic,
                "note": note,
            })

    return working_df, report


def remove_duplicate_fens(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Guarantee one row per side+FEN in the final output.

    Policy:
        1) If exact side+FEN+category duplicates exist, sum their counts.
        2) If the same side+FEN still has multiple categories, keep one row:
             - larger raw_fen_count / selection count wins
             - larger occurrence count wins
             - real row wins over synthetic row
             - smaller category wins as final tie-breaker
    """
    if df.empty or not DEDUPLICATE_FINAL_FENS:
        return df, 0

    before_unique_keys = len(df[["side", "fen"]].drop_duplicates())
    before_rows = len(df)

    work = df.copy()
    has_synthetic_col = "synthetic" in work.columns

    if not has_synthetic_col:
        work["synthetic"] = False

    if "raw_fen_count" not in work.columns:
        work["raw_fen_count"] = work["count"]

    collapsed = (
        work.groupby(["side", "fen", "category"], as_index=False)
        .agg(
            count=("count", "sum"),
            raw_fen_count=("raw_fen_count", "sum"),
            synthetic=("synthetic", "all"),
        )
    )

    selection_column = get_selection_count_column(collapsed)
    collapsed = collapsed.sort_values(
        by=["side", "fen", selection_column, "count", "synthetic", "category"],
        ascending=[True, True, False, False, True, True],
    )
    deduped = collapsed.drop_duplicates(subset=["side", "fen"], keep="first")
    deduped = deduped.reset_index(drop=True)

    if not has_synthetic_col:
        deduped = deduped.drop(columns=["synthetic"])

    removed = before_rows - len(deduped)
    if len(deduped) != before_unique_keys:
        print(
            "WARNING: deduplication sanity check failed: "
            f"unique side+FEN keys={before_unique_keys:,}, rows after={len(deduped):,}"
        )

    return deduped, removed


# =============================================================================
# Output and summary
# =============================================================================

def allowed_piece_symbols_for_side(side: str) -> Set[str]:
    """Return piece symbols allowed in compact FENs for one side.

    This validator follows the current compact-FEN settings. With the default
    settings, white rows may contain only R/P and black rows may contain only
    r/p. If you enable opponent pawns or other pieces, those symbols become
    allowed automatically.
    """
    side_clean = side.lower().strip()
    if side_clean not in {"white", "black"}:
        raise ValueError("side must be 'white' or 'black'.")

    selected_symbols: Set[str] = set()
    opponent_symbols: Set[str] = set()

    if side_clean == "white":
        if KEEP_SELECTED_SIDE_KING:
            selected_symbols.add("K")
        if KEEP_SELECTED_SIDE_PAWNS:
            selected_symbols.add("P")
        if KEEP_SELECTED_SIDE_ROOKS:
            selected_symbols.add("R")
        if KEEP_SELECTED_SIDE_NON_ROOK_PIECES:
            selected_symbols.update(["Q", "B", "N"])

        if KEEP_OPPONENT_KING:
            opponent_symbols.add("k")
        if KEEP_OPPONENT_PAWNS:
            opponent_symbols.add("p")
        if KEEP_OPPONENT_PIECES:
            opponent_symbols.update(["q", "r", "b", "n"])

    else:  # black selected side
        if KEEP_SELECTED_SIDE_KING:
            selected_symbols.add("k")
        if KEEP_SELECTED_SIDE_PAWNS:
            selected_symbols.add("p")
        if KEEP_SELECTED_SIDE_ROOKS:
            selected_symbols.add("r")
        if KEEP_SELECTED_SIDE_NON_ROOK_PIECES:
            selected_symbols.update(["q", "b", "n"])

        if KEEP_OPPONENT_KING:
            opponent_symbols.add("K")
        if KEEP_OPPONENT_PAWNS:
            opponent_symbols.add("P")
        if KEEP_OPPONENT_PIECES:
            opponent_symbols.update(["Q", "R", "B", "N"])

    return selected_symbols | opponent_symbols


def validate_compact_fen_piece_content(df: pd.DataFrame) -> None:
    """Raise an error if a final compact FEN contains pieces not allowed by settings."""
    if df.empty:
        return

    non_piece_chars = set("12345678/")
    invalid_examples: List[Dict[str, object]] = []

    for row in df[["side", "fen"]].itertuples(index=False):
        allowed = allowed_piece_symbols_for_side(row.side)
        pieces_in_fen = set(str(row.fen)) - non_piece_chars
        invalid = pieces_in_fen - allowed
        if invalid:
            invalid_examples.append({
                "side": row.side,
                "fen": row.fen,
                "invalid_symbols": "".join(sorted(invalid)),
                "allowed_symbols": "".join(sorted(allowed)),
            })
            if len(invalid_examples) >= 5:
                break

    if invalid_examples:
        example_text = pd.DataFrame(invalid_examples).to_string(index=False)
        raise ValueError(
            "Compact FEN piece-content validation failed. Examples:\n"
            + example_text
        )

    print("\nCompact FEN piece-content check passed.")
    for side in sorted(df["side"].unique()):
        allowed = "".join(sorted(allowed_piece_symbols_for_side(side)))
        print(f"  {side} rows allowed piece symbols: {allowed if allowed else '(none)'}")


def save_outputs(df: pd.DataFrame, output_dir: Path, side_setting: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if side_setting == "both":
        if SAVE_SEPARATE_SIDE_FILES and not df.empty:
            for side, side_df in df.groupby("side"):
                side_path = output_dir / f"{OUTPUT_PREFIX}_{side}.csv"
                side_df.to_csv(side_path, index=False)
                print(f"Saved {side} output: {side_path}")

        if SAVE_COMBINED_BOTH_FILE:
            combined_path = output_dir / f"{OUTPUT_PREFIX}_both.csv"
            df.to_csv(combined_path, index=False)
            print(f"Saved combined output: {combined_path}")
        else:
            print("Skipped combined output because SAVE_COMBINED_BOTH_FILE = False")

    else:
        single_path = output_dir / f"{OUTPUT_PREFIX}_{side_setting}.csv"
        df.to_csv(single_path, index=False)
        print(f"Saved {side_setting} output: {single_path}")


def print_grouped_counts(df: pd.DataFrame, title: str, count_column: Optional[str] = None) -> None:
    if df.empty:
        return

    print(f"\n{title}")
    if count_column is None:
        table = (
            df.groupby(["side", "category"])
            .size()
            .rename("rows")
            .reset_index()
            .sort_values(["side", "category"])
        )
    else:
        output_name = "raw_fens" if count_column == "raw_fen_count" else "occurrences"
        table = (
            df.groupby(["side", "category"])[count_column]
            .sum()
            .rename(output_name)
            .reset_index()
            .sort_values(["side", "category"])
        )
    print(table.to_string(index=False))


def print_summary(
    df_raw: pd.DataFrame,
    df_final: pd.DataFrame,
    num_conflicts: int,
    synthetic_report: Optional[List[Dict[str, object]]] = None,
    cap_report: Optional[List[Dict[str, object]]] = None,
    final_cap_report: Optional[List[Dict[str, object]]] = None,
    duplicate_fens_removed: int = 0,
) -> None:
    print("\nComplete!")
    print(f"Unique side/FEN/category rows before conflict resolution: {len(df_raw):,}")
    print(f"Compact FEN label conflicts found: {num_conflicts:,}")
    print(f"Duplicate FEN rows removed before saving: {duplicate_fens_removed:,}")
    print(f"Rows in final output: {len(df_final):,}")

    print_grouped_counts(df_raw, "Raw category counts by side:")
    print_grouped_counts(df_raw, "Raw occurrence counts by side/category:", count_column="count")
    if "raw_fen_count" in df_raw.columns:
        print_grouped_counts(df_raw, "Raw distinct raw-FEN counts by side/category:", count_column="raw_fen_count")

    print_grouped_counts(df_final, "Final category counts by side:")
    print_grouped_counts(df_final, "Final total occurrence counts by side/category:", count_column="count")
    if "raw_fen_count" in df_final.columns:
        print_grouped_counts(df_final, "Final distinct raw-FEN counts by side/category:", count_column="raw_fen_count")

    if cap_report:
        print("\nReal-row cap report, applied before synthetic augmentation:")
        print(pd.DataFrame(cap_report).to_string(index=False))

    if final_cap_report:
        removed_total = sum(int(row.get("removed_rows", 0)) for row in final_cap_report)
        if removed_total > 0:
            print("\nFinal safety cap report, applied after synthetic augmentation/deduplication:")
            print(pd.DataFrame(final_cap_report).to_string(index=False))
        else:
            print("\nFinal safety cap report: no additional rows removed")

    if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
        synthetic_df = df_final[df_final["synthetic"] == True]
        if not synthetic_df.empty:
            print("\nSynthetic rows added by side/category:")
            print(
                synthetic_df.groupby(["side", "category"])
                .size()
                .rename("synthetic_rows")
                .reset_index()
                .sort_values(["side", "category"])
                .to_string(index=False)
            )
        else:
            print("\nSynthetic rows added by side/category: none")

    if synthetic_report:
        print("\nSynthetic augmentation report:")
        print(pd.DataFrame(synthetic_report).to_string(index=False))


# =============================================================================
# Main script
# =============================================================================

def main() -> None:
    side_setting = SIDE_TO_ANALYZE.lower().strip()
    colors = selected_colors(side_setting)

    counter, raw_fen_sets = process_pgn_files(PGN_FILES, colors)
    df_raw = counter_to_dataframe(counter, raw_fen_sets)

    df_resolved, num_conflicts = resolve_label_conflicts(df_raw)
    df_filtered = filter_output_rows(df_resolved)

    # Cap real PGN-derived rows before deciding whether synthetic rows are needed.
    df_capped, cap_report = cap_real_rows_by_side_category(df_filtered)

    df_augmented, synthetic_report = add_synthetic_samples_for_rare_categories(df_capped)
    df_final, duplicate_fens_removed = remove_duplicate_fens(df_augmented)

    # Final safety cap. This should normally remove zero rows if the pre-synthetic
    # cap worked, but it guarantees the saved CSV never exceeds the configured cap.
    df_final, final_cap_report = enforce_final_cap_by_side_category(df_final)

    # Nice stable ordering for inspection.
    if not df_final.empty:
        sort_cols = ["side", "category"]
        ascending = [True, True]
        if "raw_fen_count" in df_final.columns:
            sort_cols.append("raw_fen_count")
            ascending.append(False)
        sort_cols.extend(["count", "fen"])
        ascending.extend([False, True])
        df_final = df_final.sort_values(
            by=sort_cols,
            ascending=ascending,
        ).reset_index(drop=True)

    if not ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
        df_final = df_final.drop(columns=["synthetic"])

    validate_compact_fen_piece_content(df_final)
    save_outputs(df_final, OUTPUT_DIR, side_setting)
    print_summary(
        df_raw=df_raw,
        df_final=df_final,
        num_conflicts=num_conflicts,
        synthetic_report=synthetic_report,
        cap_report=cap_report,
        final_cap_report=final_cap_report,
        duplicate_fens_removed=duplicate_fens_removed,
    )


if __name__ == "__main__":
    main()

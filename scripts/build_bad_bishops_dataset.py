"""
Build compact bad-bishop datasets from PGN files.

This script reads one or more PGN files, replays the mainline positions, and
creates side-specific compact board-only FEN datasets for bad-bishop
classification. The compact FEN keeps selected-side bishops, selected-side
pawns, and opponent pawns according to the compact FEN configuration.

Labels:
    0 = no bad bishops
    1 = one bad bishop
    2 = two bad bishops

A bishop is labeled as bad when it is restricted by its own pawn structure and
has low diagonal mobility and/or direct blockage by own pawns.

Outputs:
    {OUTPUT_PREFIX}_white.csv
    {OUTPUT_PREFIX}_black.csv

Output columns:
    side      : "white" or "black"
    fen       : compact board-only FEN used for model training
    category  : integer class label
    count     : number of raw PGN positions mapped to this compact FEN/category
    synthetic : optional flag for generated augmentation rows

Requirements:
    python-chess, pandas
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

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
OUTPUT_PREFIX = "bad_bishops"

# When SIDE_TO_ANALYZE = "both", save only separate side files by default:
#     bad_bishops_white.csv
#     bad_bishops_black.csv
# Set True only if you also want one master file with both sides together.
SAVE_COMBINED_BOTH_FILE = False
SAVE_SEPARATE_SIDE_FILES = True

# If None, read every game. Use a small integer for quick tests.
MAX_GAMES_PER_FILE: Optional[int] = None

# Include starting position before moves are played.
INCLUDE_INITIAL_POSITION = True

# Filtering policy.
# Keep all category-2 rows because two bad bishops are rare.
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
# are resolved by highest count, preferring real rows over synthetic rows.
DEDUPLICATE_FINAL_FENS = True

# Compact-FEN pawn rule.
# For the selected side, all own pawns are always kept because they define the
# bishop's pawn chain. Opponent pawns are kept only after they have moved from
# their original starting rank. This removes many duplicate/noisy opening-like
# opponent pawn structures while still preserving opponent pawns that can affect
# blocked pawn chains and bishop activity.
# Choose: "moved_only", "all", or "none".
OPPONENT_PAWNS_IN_COMPACT_FEN = "all"


# Synthetic augmentation for rare categories.
# After filtering/conflict resolution, if a category is less than this fraction
# within each side, the script will create conservative synthetic compact FENs.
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
# the opposite side's same category as templates. Example: if black category 2
# exists but white category 2 is rare, transform black patterns into white
# patterns by flipping ranks and swapping piece colors. This is useful because
# bad-bishop structure is mostly color-symmetric.
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC = True
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR = True
SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE = 80

# Keep a flag in the output so synthetic rows can be inspected or filtered later.
# Set False if downstream code expects exactly side, fen, category, count.
ADD_SYNTHETIC_FLAG_COLUMN = True


# =============================================================================
# Bad-bishop definition thresholds
# =============================================================================

# A bishop with mobility <= this value is considered restricted.
# Mobility counts empty diagonal squares plus capturable enemy pieces.
LOW_MOBILITY_THRESHOLD = 5
VERY_LOW_MOBILITY_THRESHOLD = 3

# Minimum score needed to call a bishop bad.
# You can tune this after visual inspection of sampled FENs.
BAD_BISHOP_SCORE_THRESHOLD = 4

# Central pawn files. Same-color pawns on these files matter more because they
# usually form the pawn chain that restricts a bishop.
CENTRAL_FILES = {2, 3, 4, 5}  # c, d, e, f files

BISHOP_DIRECTIONS = [
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
]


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


def is_light_square(square: chess.Square) -> bool:
    """Return True for light square, False for dark square."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    # a1 is dark, so light squares have odd file+rank.
    return (file_idx + rank_idx) % 2 == 1


def pawn_is_on_original_rank(square: chess.Square, color: chess.Color) -> bool:
    """Return True if a pawn is still on its normal starting rank.

    White pawns start on rank 2, which is python-chess rank index 1.
    Black pawns start on rank 7, which is python-chess rank index 6.
    For legal pawn positions, checking the starting rank is equivalent to
    checking whether the pawn has not moved from its original pawn row.
    """
    rank_idx = chess.square_rank(square)
    return rank_idx == (1 if color == chess.WHITE else 6)


def should_keep_opponent_pawn(square: chess.Square, color: chess.Color) -> bool:
    """Return whether an opponent pawn should be kept in compact FEN."""
    rule = OPPONENT_PAWNS_IN_COMPACT_FEN.lower().strip()
    if rule == "all":
        return True
    if rule == "none":
        return False
    if rule == "moved_only":
        return not pawn_is_on_original_rank(square, color)
    raise ValueError(
        "OPPONENT_PAWNS_IN_COMPACT_FEN must be 'moved_only', 'all', or 'none'."
    )


def is_pawn_blocked(board: chess.Board, pawn_square: chess.Square, color: chess.Color) -> bool:
    """Return True if the pawn has a piece directly in front of it."""
    file_idx = chess.square_file(pawn_square)
    rank_idx = chess.square_rank(pawn_square)
    next_rank = rank_idx + 1 if color == chess.WHITE else rank_idx - 1

    if next_rank < 0 or next_rank > 7:
        return True

    front_square = chess.square(file_idx, next_rank)
    return board.piece_at(front_square) is not None


# =============================================================================
# Bishop mobility and pawn-structure analysis
# =============================================================================

def bishop_ray_analysis(
    board: chess.Board,
    bishop_square: chess.Square,
    color: chess.Color,
) -> Dict[str, object]:
    """
    Analyze bishop diagonal mobility and first blockers.

    mobility:
        Number of squares the bishop can move to on open diagonals.
        Empty squares count. Enemy occupied first-blocker squares count because
        they are capturable. Own occupied first-blocker squares do not count.

    own_pawn_blockers:
        Number of first blockers on bishop diagonals that are own pawns.
        This is a strong sign of a bad bishop.
    """
    mobility = 0
    own_blockers = 0
    own_pawn_blockers = 0
    enemy_blockers = 0
    open_rays = 0
    blocker_squares: Set[chess.Square] = set()

    start_file = chess.square_file(bishop_square)
    start_rank = chess.square_rank(bishop_square)

    for df, dr in BISHOP_DIRECTIONS:
        file_idx = start_file + df
        rank_idx = start_rank + dr
        found_blocker = False

        while 0 <= file_idx <= 7 and 0 <= rank_idx <= 7:
            sq = chess.square(file_idx, rank_idx)
            piece = board.piece_at(sq)

            if piece is None:
                mobility += 1
            else:
                found_blocker = True
                blocker_squares.add(sq)

                if piece.color == color:
                    own_blockers += 1
                    if piece.piece_type == chess.PAWN:
                        own_pawn_blockers += 1
                else:
                    # Capturable enemy piece also counts as one mobility square.
                    mobility += 1
                    enemy_blockers += 1
                break

            file_idx += df
            rank_idx += dr

        if not found_blocker:
            open_rays += 1

    return {
        "mobility": mobility,
        "own_blockers": own_blockers,
        "own_pawn_blockers": own_pawn_blockers,
        "enemy_blockers": enemy_blockers,
        "open_rays": open_rays,
        "blocker_squares": blocker_squares,
    }


def own_pawn_color_features(
    board: chess.Board,
    color: chess.Color,
    bishop_square: chess.Square,
) -> Dict[str, int]:
    """
    Count own pawns by color complex relative to the bishop.

    A bad bishop is usually restricted by own pawns fixed on the same color as
    the bishop. Central same-color pawns and blocked same-color pawns receive
    extra attention in the scoring function.
    """
    bishop_light = is_light_square(bishop_square)

    same_color_pawns = 0
    opposite_color_pawns = 0
    central_same_color_pawns = 0
    blocked_same_color_pawns = 0

    for pawn_square in board.pieces(chess.PAWN, color):
        same_color = is_light_square(pawn_square) == bishop_light

        if same_color:
            same_color_pawns += 1

            if chess.square_file(pawn_square) in CENTRAL_FILES:
                central_same_color_pawns += 1

            if is_pawn_blocked(board, pawn_square, color):
                blocked_same_color_pawns += 1
        else:
            opposite_color_pawns += 1

    return {
        "same_color_pawns": same_color_pawns,
        "opposite_color_pawns": opposite_color_pawns,
        "central_same_color_pawns": central_same_color_pawns,
        "blocked_same_color_pawns": blocked_same_color_pawns,
        "same_color_pawn_advantage": same_color_pawns - opposite_color_pawns,
    }


def bishop_badness_score(
    board: chess.Board,
    bishop_square: chess.Square,
    color: chess.Color,
) -> Dict[str, object]:
    """
    Score one bishop.

    Operational definition used here:

    A bishop is bad if it is both:
        A) pawn-structure restricted:
           many own pawns, especially central or blocked pawns, sit on the same
           color complex as the bishop
        B) mobility restricted:
           the bishop has few usable diagonal squares and/or its diagonals are
           directly blocked by own pawns

    This rule combines pawn-color restriction, direct blockage, and diagonal mobility.
    """
    ray = bishop_ray_analysis(board, bishop_square, color)
    pawn = own_pawn_color_features(board, color, bishop_square)

    mobility = int(ray["mobility"])
    own_pawn_blockers = int(ray["own_pawn_blockers"])
    own_blockers = int(ray["own_blockers"])
    open_rays = int(ray["open_rays"])

    same_color_pawns = pawn["same_color_pawns"]
    same_color_pawn_advantage = pawn["same_color_pawn_advantage"]
    central_same_color_pawns = pawn["central_same_color_pawns"]
    blocked_same_color_pawns = pawn["blocked_same_color_pawns"]

    score = 0

    # Mobility component.
    if mobility <= VERY_LOW_MOBILITY_THRESHOLD:
        score += 3
    elif mobility <= LOW_MOBILITY_THRESHOLD:
        score += 2
    elif mobility <= 7:
        score += 1

    # Same-color pawn complex component.
    if same_color_pawn_advantage >= 2:
        score += 2
    elif same_color_pawn_advantage >= 1:
        score += 1

    if same_color_pawns >= 4:
        score += 1

    if central_same_color_pawns >= 2:
        score += 1

    if blocked_same_color_pawns >= 2:
        score += 1

    # Direct diagonal pawn blockers are strong evidence.
    if own_pawn_blockers >= 2:
        score += 2
    elif own_pawn_blockers == 1:
        score += 1

    # Extra penalty for many own blockers and no open rays.
    if own_blockers >= 3:
        score += 1

    if open_rays == 0:
        score += 1

    pawn_structure_restricted = (
        same_color_pawn_advantage >= 1
        or central_same_color_pawns >= 2
        or blocked_same_color_pawns >= 2
    )

    mobility_restricted = (
        mobility <= LOW_MOBILITY_THRESHOLD
        or own_pawn_blockers >= 1
    )

    is_bad = (
        score >= BAD_BISHOP_SCORE_THRESHOLD
        and pawn_structure_restricted
        and mobility_restricted
    )

    return {
        "is_bad": is_bad,
        "score": score,
        "mobility": mobility,
        "own_blockers": own_blockers,
        "own_pawn_blockers": own_pawn_blockers,
        "enemy_blockers": int(ray["enemy_blockers"]),
        "open_rays": open_rays,
        "blocker_squares": ray["blocker_squares"],
        **pawn,
    }


def categorize_bad_bishops(board: chess.Board, color: chess.Color) -> Tuple[int, List[chess.Square], List[Dict[str, object]]]:
    """
    Return bad-bishop category for one side.

    Returns:
        category            : 0, 1, or 2
        bad_bishop_squares  : list of bad bishop squares
        per_bishop_details  : list of feature dictionaries for inspection/debugging
    """
    bad_bishop_squares: List[chess.Square] = []
    details: List[Dict[str, object]] = []

    for bishop_square in board.pieces(chess.BISHOP, color):
        result = bishop_badness_score(board, bishop_square, color)
        result["square"] = chess.square_name(bishop_square)
        details.append(result)

        if bool(result["is_bad"]):
            bad_bishop_squares.append(bishop_square)

    return min(len(bad_bishop_squares), 2), bad_bishop_squares, details


# =============================================================================
# Compact FEN generation
# =============================================================================

def relevant_bad_bishop_squares(board: chess.Board, color: chess.Color) -> Set[chess.Square]:
    """
    Select occupied squares preserved in the compact FEN.

    Current ML/inference simplification:
        - keep all pawns of the selected side
        - keep only opponent pawns that moved from their original starting rank
        - keep only the selected side's bishops

    Why this rule?
        Own pawns define whether the selected bishop is locked behind its own
        pawn chain, so they should all stay. Opponent pawns can matter too, but
        keeping every opponent pawn creates too many near-duplicate structures,
        especially in openings where many opponent pawns are still untouched.
        Keeping only all opponent pawns preserves the opponent pawn information
        most likely to affect the position while reducing dataset size/noise.

    Note:
        The precise label is still computed from the full board before this
        simplification. The compact FEN is only the model input representation.
    """
    keep_squares: Set[chess.Square] = set()
    opponent_color = opposite_color(color)

    # Selected side: all own pawns + own bishops.
    keep_squares.update(board.pieces(chess.PAWN, color))
    keep_squares.update(board.pieces(chess.BISHOP, color))

    # Opponent side: only pawns that have moved, unless the setting says otherwise.
    for pawn_square in board.pieces(chess.PAWN, opponent_color):
        if should_keep_opponent_pawn(pawn_square, opponent_color):
            keep_squares.add(pawn_square)

    return keep_squares

def compact_board_fen_for_bad_bishop(board: chess.Board, color: chess.Color) -> str:
    """
    Create board-only compact FEN for the selected side's bad-bishop feature.

    This is the same simplification you should use at inference time:
        white model/input: keep white bishops + all white pawns + moved black pawns
        black model/input: keep black bishops + all black pawns + moved white pawns

    This is not a full legal FEN. It is a compact feature FEN for ML/data work.
    """
    keep_squares = relevant_bad_bishop_squares(board, color)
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


def simplify_fen_for_bad_bishop_model(fen: str, side: str) -> str:
    """
    Simplify any full FEN with the same rule used for dataset generation.

    Use this before feeding a new position into the trained model.

    Args:
        fen:  A full legal FEN, or at least a FEN accepted by python-chess.
        side: "white" or "black". Do not use "both" for a single model input.

    Returns:
        Board-only compact FEN containing selected-side bishops, all selected-side
        pawns, and only opponent pawns that moved from their original rank.
    """
    side_clean = side.lower().strip()
    if side_clean not in {"white", "black"}:
        raise ValueError("side must be 'white' or 'black' for inference simplification.")

    color = chess.WHITE if side_clean == "white" else chess.BLACK
    board = chess.Board(fen)
    return compact_board_fen_for_bad_bishop(board, color)


# =============================================================================
# PGN processing and DataFrame creation
# =============================================================================

def add_board_position_to_counter(
    counter: Counter,
    board: chess.Board,
    colors: Sequence[chess.Color],
) -> None:
    """Add one board position for each selected side."""
    for color in colors:
        category, _, _ = categorize_bad_bishops(board, color)
        compact_fen = compact_board_fen_for_bad_bishop(board, color)
        counter[(color_name(color), compact_fen, category)] += 1


def process_pgn_files(
    pgn_files: Iterable[Path],
    colors: Sequence[chess.Color],
) -> Counter:
    """Read PGN files and count compact FEN/category rows."""
    counter: Counter = Counter()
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
                    add_board_position_to_counter(counter, board, colors)
                    positions_in_file += 1
                    total_positions += 1

                for move in game.mainline_moves():
                    board.push(move)
                    add_board_position_to_counter(counter, board, colors)
                    positions_in_file += 1
                    total_positions += 1

        print(
            f"Finished {pgn_file_path} | "
            f"games={games_in_file:,}, board_positions={positions_in_file:,}"
        )

    print(f"\nRaw read complete: games={total_games:,}, board_positions={total_positions:,}")
    return counter


def counter_to_dataframe(counter: Counter) -> pd.DataFrame:
    rows = [
        {
            "side": side,
            "fen": fen,
            "category": category,
            "count": count,
        }
        for (side, fen, category), count in counter.items()
    ]

    if not rows:
        return pd.DataFrame(columns=["side", "fen", "category", "count"])

    return pd.DataFrame(rows)


def resolve_label_conflicts(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Resolve cases where the same side+compact FEN has multiple labels.

    This can happen if the compact FEN omits something that affects the label.
    Recommended policy is "majority": keep the most frequent label.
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
        # Sort so the most common label for each compact FEN is kept.
        df2 = df.sort_values(
            by=["side", "fen", "count", "category"],
            ascending=[True, True, False, True],
        )
        df2 = df2.drop_duplicates(subset=["side", "fen"], keep="first")
        return df2.reset_index(drop=True), num_conflicts

    raise ValueError("CONFLICT_POLICY must be 'majority', 'drop', or 'keep'.")


def filter_output_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Apply final class-frequency filtering."""
    if df.empty:
        return df

    if KEEP_ALL_CATEGORY_2:
        keep_mask = (df["category"] == 2) | (df["count"] >= MIN_COUNT_FOR_CATEGORY_0_OR_1)
    else:
        keep_mask = df["count"] >= MIN_COUNT_FOR_CATEGORY_0_OR_1

    return df[keep_mask].copy()


# =============================================================================
# Synthetic augmentation for rare categories
# =============================================================================

def compact_board_from_fen(board_fen: str) -> chess.Board:
    """Create a python-chess board from a board-only compact FEN."""
    board = chess.Board(None)
    board.set_board_fen(board_fen)
    return board


def canonical_compact_board(board: chess.Board, selected_color: chess.Color) -> chess.Board:
    """Re-apply the compact-FEN rule to any piece-placement board.

    This is especially important after synthetic mutation. A mutation can move
    an opponent pawn back onto its original rank; the compact rule should then
    omit that pawn. Canonicalization keeps training and inference identical.
    """
    compact_fen = compact_board_fen_for_bad_bishop(board, selected_color)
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

    This is the safest synthetic transformation because it preserves:
        - piece colors
        - bishop color complex
        - pawn ranks
        - diagonal blockage pattern, mirrored geometrically

    It does not require the position to be legally reachable from a game.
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


def opposite_color(color: chess.Color) -> chess.Color:
    """Return the opposite chess color."""
    return chess.BLACK if color == chess.WHITE else chess.WHITE


def opposite_side_name(side: str) -> str:
    """Return the opposite side name."""
    side_clean = side.lower().strip()
    if side_clean == "white":
        return "black"
    if side_clean == "black":
        return "white"
    raise ValueError("side must be 'white' or 'black'.")


def rank_flip_and_swap_colors_board(board: chess.Board) -> chess.Board:
    """
    Convert a white-side compact pattern into the analogous black-side pattern,
    or a black-side compact pattern into the analogous white-side pattern.

    Why rank flip + color swap?
        White pawns move toward higher ranks and black pawns move toward lower
        ranks. If we only swapped colors, pawn-blocking direction would not be
        symmetric. Flipping ranks and swapping colors preserves the geometric
        relationship between bishops and pawn chains for the opposite side.

    Example:
        black bishop + black pawn structure near ranks 7/6
        becomes
        white bishop + white pawn structure near ranks 2/3
    """
    transformed = chess.Board(None)
    for square, piece in board.piece_map().items():
        transformed.set_piece_at(
            rank_flip_square(square),
            chess.Piece(piece.piece_type, opposite_color(piece.color)),
        )
    return transformed


def bishop_candidate_destinations(board: chess.Board, square: chess.Square) -> List[chess.Square]:
    """Return empty diagonal squares the bishop could move to on the compact board."""
    destinations: List[chess.Square] = []
    start_file = chess.square_file(square)
    start_rank = chess.square_rank(square)

    for df, dr in BISHOP_DIRECTIONS:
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


def pawn_candidate_destinations(board: chess.Board, square: chess.Square, color: chess.Color) -> List[chess.Square]:
    """
    Return conservative one-square forward/backward pawn shifts.

    These are not meant to reproduce legal game history. They are small local
    perturbations of the pawn structure. The generated FEN is accepted only if
    the bad-bishop label recomputed from the compact board stays unchanged.
    """
    destinations: List[chess.Square] = []
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)

    # Try both directions because a static training position could have arrived
    # from many move orders. Avoid promotion/back-rank pawn squares.
    for dr in (-1, 1):
        new_rank = rank_idx + dr
        if not 1 <= new_rank <= 6:
            continue

        dest = chess.square(file_idx, new_rank)
        if board.piece_at(dest) is None:
            destinations.append(dest)

    return destinations


def random_mutated_compact_board(
    board: chess.Board,
    selected_color: chess.Color,
    rng: random.Random,
) -> Optional[chess.Board]:
    """
    Make one small synthetic mutation of the compact board.

    Allowed mutations:
        - move one selected-side bishop along an empty diagonal
        - shift one pawn one square forward/backward if empty

    The caller must recompute the label and keep the sample only if the label is
    unchanged. This keeps synthetic labels much safer than blind random edits.
    """
    mutated = clone_piece_board(board)
    candidates = list(mutated.piece_map().items())
    rng.shuffle(candidates)

    for square, piece in candidates:
        destinations: List[chess.Square] = []

        if piece.piece_type == chess.BISHOP and piece.color == selected_color:
            destinations = bishop_candidate_destinations(mutated, square)
        elif piece.piece_type == chess.PAWN:
            destinations = pawn_candidate_destinations(mutated, square, piece.color)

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


def synthetic_row_from_board(
    side: str,
    board: chess.Board,
    category: int,
    synthetic_tag: bool = True,
) -> Dict[str, object]:
    color = chess.WHITE if side == "white" else chess.BLACK
    compact_fen = compact_board_fen_for_bad_bishop(board, color)
    row: Dict[str, object] = {
        "side": side,
        "fen": compact_fen,
        "category": int(category),
        "count": SYNTHETIC_COUNT_VALUE,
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

        recomputed_category, _, _ = categorize_bad_bishops(candidate_board, color)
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
    """
    Generate target-side samples by mimicking the opposite side's same category.

    Example:
        If target_side == "white" and white category 2 is rare, but black
        category 2 has examples, each black compact FEN is transformed into a
        white compact FEN by:
            1) flipping ranks vertically, and
            2) swapping colors of all pieces.

    This produces compact FENs that match the same inference rule:
        selected-side bishops + all selected-side pawns + all opponent pawns.

    The transformed row is accepted only if the bad-bishop label recomputed for
    the target side still equals the selected category.
    """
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

        recomputed_category, _, _ = categorize_bad_bishops(candidate_board, target_color)
        if recomputed_category != category:
            return False

        existing_fens.add(compact_fen)
        new_rows.append(synthetic_row_from_board(target_side, candidate_board, category))
        return True

    # 1) Deterministic cross-side transformation.
    transformed_boards: List[chess.Board] = []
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
    #    This is useful when the opposite side has only a few seeds.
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


def add_synthetic_samples_for_rare_categories(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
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
            n_needed = needed_synthetic_rows(
                current,
                total,
                SYNTHETIC_MIN_CATEGORY_FRACTION,
            )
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
                    working_df = pd.concat(
                        [working_df, pd.DataFrame(same_side_rows)],
                        ignore_index=True,
                    )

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
                    working_df = pd.concat(
                        [working_df, pd.DataFrame(mimic_rows)],
                        ignore_index=True,
                    )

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

    Why this is needed:
        The compact FEN intentionally removes many pieces. Different full-board
        positions can collapse into the same compact FEN, and synthetic
        augmentation can also occasionally produce a FEN that already exists.

    Policy:
        1) If exact side+FEN+category duplicates exist, sum their counts.
        2) If the same side+FEN still has multiple categories, keep one row:
             - larger count wins
             - real row wins over synthetic row
             - smaller category wins as final tie-breaker

    The output therefore has no duplicate FENs within white.csv or black.csv.
    """
    if df.empty or not DEDUPLICATE_FINAL_FENS:
        return df, 0

    before_unique_keys = len(df[["side", "fen"]].drop_duplicates())
    before_rows = len(df)

    work = df.copy()
    has_synthetic_col = "synthetic" in work.columns

    if not has_synthetic_col:
        work["synthetic"] = False

    # Collapse exact category duplicates first. A row is considered synthetic only
    # if all rows that collapsed into it were synthetic; any real source keeps it real.
    collapsed = (
        work.groupby(["side", "fen", "category"], as_index=False)
        .agg(
            count=("count", "sum"),
            synthetic=("synthetic", "all"),
        )
    )

    # Resolve remaining category conflicts for the same side+FEN.
    collapsed = collapsed.sort_values(
        by=["side", "fen", "count", "synthetic", "category"],
        ascending=[True, True, False, True, True],
    )
    deduped = collapsed.drop_duplicates(subset=["side", "fen"], keep="first")
    deduped = deduped.reset_index(drop=True)

    if not has_synthetic_col:
        deduped = deduped.drop(columns=["synthetic"])

    # Rows removed means actual row reduction. before_unique_keys is kept only as
    # a sanity check: len(deduped) should equal the number of unique side+FEN keys.
    removed = before_rows - len(deduped)
    if len(deduped) != before_unique_keys:
        print(
            "WARNING: deduplication sanity check failed: "
            f"unique side+FEN keys={before_unique_keys:,}, rows after={len(deduped):,}"
        )

    return deduped, removed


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
        # For single-side runs, always save the selected side file.
        single_path = output_dir / f"{OUTPUT_PREFIX}_{side_setting}.csv"
        df.to_csv(single_path, index=False)
        print(f"Saved {side_setting} output: {single_path}")


def print_summary(
    df_raw: pd.DataFrame,
    df_final: pd.DataFrame,
    num_conflicts: int,
    synthetic_report: Optional[List[Dict[str, object]]] = None,
    duplicate_fens_removed: int = 0,
) -> None:
    print("\nComplete!")
    print(f"Unique side/FEN/category rows before conflict resolution: {len(df_raw):,}")
    print(f"Compact FEN label conflicts found: {num_conflicts:,}")
    print(f"Duplicate FEN rows removed before saving: {duplicate_fens_removed:,}")
    print(f"Rows in final output: {len(df_final):,}")

    if not df_final.empty:
        print("\nFinal category counts by side:")
        print(
            df_final.groupby(["side", "category"])
            .size()
            .rename("rows")
            .reset_index()
            .sort_values(["side", "category"])
            .to_string(index=False)
        )

        if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
            print("\nSynthetic rows added by side/category:")
            print(
                df_final[df_final["synthetic"] == True]
                .groupby(["side", "category"])
                .size()
                .rename("synthetic_rows")
                .reset_index()
                .sort_values(["side", "category"])
                .to_string(index=False)
            )

    if synthetic_report:
        print("\nSynthetic augmentation report:")
        print(pd.DataFrame(synthetic_report).to_string(index=False))

        print("\nFinal total occurrence counts by side/category:")
        print(
            df_final.groupby(["side", "category"])["count"]
            .sum()
            .rename("occurrences")
            .reset_index()
            .sort_values(["side", "category"])
            .to_string(index=False)
        )


# =============================================================================
# Main script
# =============================================================================

def main() -> None:
    side_setting = SIDE_TO_ANALYZE.lower().strip()
    colors = selected_colors(side_setting)

    counter = process_pgn_files(PGN_FILES, colors)
    df_raw = counter_to_dataframe(counter)

    df_resolved, num_conflicts = resolve_label_conflicts(df_raw)
    df_filtered = filter_output_rows(df_resolved)
    df_augmented, synthetic_report = add_synthetic_samples_for_rare_categories(df_filtered)
    df_final, duplicate_fens_removed = remove_duplicate_fens(df_augmented)

    # Nice stable ordering for inspection.
    if not df_final.empty:
        df_final = df_final.sort_values(
            by=["side", "category", "count", "fen"],
            ascending=[True, True, False, True],
        ).reset_index(drop=True)

    if not ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_final.columns:
        df_final = df_final.drop(columns=["synthetic"])

    save_outputs(df_final, OUTPUT_DIR, side_setting)
    print_summary(
        df_raw=df_raw,
        df_final=df_final,
        num_conflicts=num_conflicts,
        synthetic_report=synthetic_report,
        duplicate_fens_removed=duplicate_fens_removed,
    )


if __name__ == "__main__":
    main()

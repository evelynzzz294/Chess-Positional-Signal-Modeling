"""
Build compact knight-outpost datasets from PGN files.

This script reads one or more PGN files, replays the mainline positions, and
creates side-specific compact board-only FEN datasets for knight-outpost
classification. It keeps only the pieces needed by the outpost rule: selected-
side knights, selected-side pawns, and opponent pawns according to the compact
FEN configuration.

Labels:
    0 = no knight outpost
    1 = one knight outpost
    2 = two or more knight outposts

A knight outpost is defined as a selected-side knight that is on an advanced
rank, protected by an own pawn, not currently attacked by opponent pawns, and not
attackable by simple future opponent pawn advances.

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
OUTPUT_PREFIX = "outposts"

# When SIDE_TO_ANALYZE = "both", save only separate side files by default:
#     outposts_white.csv
#     outposts_black.csv
# Set True only if you also want one master file with both sides together.
SAVE_COMBINED_BOTH_FILE = False
SAVE_SEPARATE_SIDE_FILES = True

# If SIDE_TO_ANALYZE is only "white" or "black", this still collects the opposite
# side internally so opposite-side mimic synthetic augmentation has templates.
# Only the selected side is saved.
COLLECT_BOTH_SIDES_FOR_SYNTHETIC_MIMIC = True

# If None, read every game. Use a small integer for quick tests.
MAX_GAMES_PER_FILE: Optional[int] = None

# Include starting position before moves are played.
INCLUDE_INITIAL_POSITION = True

# Filtering policy.
# Set MIN_COUNT_FOR_CATEGORY_0_OR_1 = 1 to keep every unique row.
MIN_COUNT_FOR_CATEGORY_0_OR_1 = 1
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
# For the selected side, all own pawns are always kept because they protect
# outpost knights. Selected-side knights are also always kept.
# Opponent pawns are configurable because they decide whether outpost squares
# can be attacked now or by future pawn advances.
# Choose: "all", "moved_only", or "none".
OPPONENT_PAWNS_IN_COMPACT_FEN = "all"


# Synthetic augmentation for rare categories.
# After filtering/conflict resolution, if a category is less than this fraction
# within each side, the script creates conservative synthetic compact FENs.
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
# patterns by flipping ranks and swapping piece colors.
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC = True
SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC_FILE_MIRROR = True
SYNTHETIC_MAX_RANDOM_ATTEMPTS_PER_NEEDED_SAMPLE = 80

# Keep a flag in the output so synthetic rows can be inspected or filtered later.
# Set False if downstream code expects exactly side, fen, category, count.
ADD_SYNTHETIC_FLAG_COLUMN = True


# =============================================================================
# Category downsizing / row cap
# =============================================================================

# If any side/category group has this many rows or more, randomly keep only
# CATEGORY_DOWNSIZE_TARGET_ROWS rows. This is applied before synthetic
# augmentation and again immediately before saving as a safety cap.
ENABLE_CATEGORY_DOWNSIZING = True
CATEGORY_DOWNSIZE_THRESHOLD_ROWS = 80_000
CATEGORY_DOWNSIZE_TARGET_ROWS = 80_000
CATEGORY_DOWNSIZE_RANDOM_SEED = 42


# =============================================================================
# Outpost definition settings
# =============================================================================

# Candidate ranks are 1-based rank numbers from White's perspective.
WHITE_OUTPOST_RANKS = {4, 5, 6}
BLACK_OUTPOST_RANKS = {3, 4, 5}

# Simple future pawn-advance test.
# If True, non-pawn pieces are treated as blockers for future pawn advances.
# This is best when labeling from full PGN boards.
FUTURE_PAWN_ADVANCE_RESPECTS_BLOCKERS = True

# If True, labels for real PGN positions are computed from the full board before
# compact simplification. This mirrors the bad-bishops script pattern.
# With OPPONENT_PAWNS_IN_COMPACT_FEN = "all", the compact FEN usually preserves
# the key outpost information. With "moved_only" or "none", label conflicts are
# more likely and will be handled by CONFLICT_POLICY.
LABEL_REAL_POSITIONS_FROM_FULL_BOARD = True

KNIGHT_OFFSETS = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
]


# =============================================================================
# Basic helpers
# =============================================================================

def color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def opposite_color(color: chess.Color) -> chess.Color:
    return chess.BLACK if color == chess.WHITE else chess.WHITE


def opposite_side_name(side: str) -> str:
    side_clean = side.lower().strip()
    if side_clean == "white":
        return "black"
    if side_clean == "black":
        return "white"
    raise ValueError("side must be 'white' or 'black'.")


def color_from_side_name(side: str) -> chess.Color:
    side_clean = side.lower().strip()
    if side_clean == "white":
        return chess.WHITE
    if side_clean == "black":
        return chess.BLACK
    raise ValueError("side must be 'white' or 'black'.")


def selected_colors(side: str) -> List[chess.Color]:
    side = side.lower().strip()
    if side == "white":
        return [chess.WHITE]
    if side == "black":
        return [chess.BLACK]
    if side == "both":
        return [chess.WHITE, chess.BLACK]
    raise ValueError("SIDE_TO_ANALYZE must be 'white', 'black', or 'both'.")


def colors_to_collect(side: str) -> List[chess.Color]:
    """Return colors to collect internally.

    If a single side is selected, optionally collect both sides so opposite-side
    mimic synthetic generation can still use the other side as templates.
    """
    side_clean = side.lower().strip()
    output_colors = selected_colors(side_clean)

    if (
        side_clean in {"white", "black"}
        and ENABLE_SYNTHETIC_AUGMENTATION
        and SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC
        and COLLECT_BOTH_SIDES_FOR_SYNTHETIC_MIMIC
    ):
        return [chess.WHITE, chess.BLACK]

    return output_colors


def pawn_is_on_original_rank(square: chess.Square, color: chess.Color) -> bool:
    """Return True if a pawn is still on its normal starting rank."""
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
        "OPPONENT_PAWNS_IN_COMPACT_FEN must be 'all', 'moved_only', or 'none'."
    )


def in_bounds(file_idx: int, rank_idx: int) -> bool:
    return 0 <= file_idx <= 7 and 0 <= rank_idx <= 7


def category_from_count(n_outposts: int) -> int:
    if n_outposts <= 0:
        return 0
    if n_outposts == 1:
        return 1
    return 2


# =============================================================================
# Outpost detection
# =============================================================================

def pawn_source_squares_attacking_square(
    target_square: chess.Square,
    pawn_color: chess.Color,
) -> List[chess.Square]:
    """Return possible source squares of pawns of pawn_color attacking target_square.

    White pawns attack one rank upward. Therefore, a white pawn attacking a target
    square must be one rank below the target.

    Black pawns attack one rank downward. Therefore, a black pawn attacking a
    target square must be one rank above the target.
    """
    target_file = chess.square_file(target_square)
    target_rank = chess.square_rank(target_square)

    source_rank = target_rank - 1 if pawn_color == chess.WHITE else target_rank + 1
    sources: List[chess.Square] = []

    for source_file in (target_file - 1, target_file + 1):
        if in_bounds(source_file, source_rank):
            sources.append(chess.square(source_file, source_rank))

    return sources


def square_has_pawn(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    piece = board.piece_at(square)
    return piece is not None and piece.piece_type == chess.PAWN and piece.color == color


def is_protected_by_own_pawn(
    board: chess.Board,
    square: chess.Square,
    color: chess.Color,
) -> bool:
    for source_square in pawn_source_squares_attacking_square(square, color):
        if square_has_pawn(board, source_square, color):
            return True
    return False


def is_attacked_by_opponent_pawn_now(
    board: chess.Board,
    square: chess.Square,
    color: chess.Color,
) -> bool:
    opponent = opposite_color(color)
    for source_square in pawn_source_squares_attacking_square(square, opponent):
        if square_has_pawn(board, source_square, opponent):
            return True
    return False


def is_advanced_knight_square(square: chess.Square, color: chess.Color) -> bool:
    """Return True if the square is in the side's outpost candidate rank zone."""
    rank_number = chess.square_rank(square) + 1
    if color == chess.WHITE:
        return rank_number in WHITE_OUTPOST_RANKS
    return rank_number in BLACK_OUTPOST_RANKS


def first_piece_on_file_toward_pawn_source(
    board: chess.Board,
    source_square: chess.Square,
    pawn_color: chess.Color,
) -> Optional[Tuple[chess.Square, chess.Piece]]:
    """Return the first piece that could block or be the future attacking pawn.

    source_square is the square where an opponent pawn would need to stand to
    attack the candidate outpost square.

    For black pawns, scan upward from source_square because black pawns move down.
    For white pawns, scan downward from source_square because white pawns move up.
    """
    file_idx = chess.square_file(source_square)
    source_rank = chess.square_rank(source_square)

    if pawn_color == chess.BLACK:
        rank_range = range(source_rank + 1, 8)
    else:
        rank_range = range(source_rank - 1, -1, -1)

    for rank_idx in rank_range:
        sq = chess.square(file_idx, rank_idx)
        piece = board.piece_at(sq)
        if piece is not None:
            return sq, piece

    return None


def can_be_attacked_by_future_opponent_pawn_advance(
    board: chess.Board,
    square: chess.Square,
    color: chess.Color,
) -> bool:
    """Return True if an opponent pawn can later advance to attack square.

    This is intentionally simple and static. It checks whether an opponent pawn
    on an adjacent file has a clear straight path to the pawn-source square from
    which it would attack the candidate knight.

    It does not model captures, piece sacrifices, or long tactical sequences.
    """
    opponent = opposite_color(color)

    for source_square in pawn_source_squares_attacking_square(square, opponent):
        # If source_square is currently occupied, a pawn cannot simply advance
        # into it. Immediate pawn attacks are already handled separately.
        if FUTURE_PAWN_ADVANCE_RESPECTS_BLOCKERS and board.piece_at(source_square) is not None:
            continue

        first = first_piece_on_file_toward_pawn_source(board, source_square, opponent)
        if first is None:
            continue

        _, piece = first
        if piece.piece_type == chess.PAWN and piece.color == opponent:
            return True

    return False


def is_knight_outpost(
    board: chess.Board,
    knight_square: chess.Square,
    color: chess.Color,
) -> bool:
    piece = board.piece_at(knight_square)

    if piece is None or piece.piece_type != chess.KNIGHT or piece.color != color:
        return False

    if not is_advanced_knight_square(knight_square, color):
        return False

    if not is_protected_by_own_pawn(board, knight_square, color):
        return False

    if is_attacked_by_opponent_pawn_now(board, knight_square, color):
        return False

    if can_be_attacked_by_future_opponent_pawn_advance(board, knight_square, color):
        return False

    return True


def categorize_outposts(
    board: chess.Board,
    color: chess.Color,
) -> Tuple[int, List[chess.Square]]:
    """Return outpost category and outpost knight squares for one side."""
    outpost_squares: List[chess.Square] = []

    for knight_square in board.pieces(chess.KNIGHT, color):
        if is_knight_outpost(board, knight_square, color):
            outpost_squares.append(knight_square)

    return category_from_count(len(outpost_squares)), outpost_squares


# =============================================================================
# Compact FEN generation
# =============================================================================

def relevant_outpost_squares(board: chess.Board, color: chess.Color) -> Set[chess.Square]:
    """Select occupied squares preserved in the compact FEN.

    Compact-FEN rule:
        - keep selected-side knights
        - keep all selected-side pawns
        - keep opponent pawns according to OPPONENT_PAWNS_IN_COMPACT_FEN
        - remove all other pieces
    """
    keep_squares: Set[chess.Square] = set()
    opponent = opposite_color(color)

    keep_squares.update(board.pieces(chess.KNIGHT, color))
    keep_squares.update(board.pieces(chess.PAWN, color))

    for pawn_square in board.pieces(chess.PAWN, opponent):
        if should_keep_opponent_pawn(pawn_square, opponent):
            keep_squares.add(pawn_square)

    return keep_squares


def compact_board_fen_for_outpost(board: chess.Board, color: chess.Color) -> str:
    """Create board-only compact FEN for the selected side's outpost feature."""
    keep_squares = relevant_outpost_squares(board, color)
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


def simplify_fen_for_outpost_model(fen: str, side: str) -> str:
    """Simplify any full FEN with the same rule used for dataset generation.

    Use this before feeding a new position into a trained outpost model.
    """
    side_clean = side.lower().strip()
    if side_clean not in {"white", "black"}:
        raise ValueError("side must be 'white' or 'black' for inference simplification.")

    color = color_from_side_name(side_clean)
    board = chess.Board(fen)
    return compact_board_fen_for_outpost(board, color)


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
        compact_fen = compact_board_fen_for_outpost(board, color)

        if LABEL_REAL_POSITIONS_FROM_FULL_BOARD:
            category, _ = categorize_outposts(board, color)
        else:
            compact_board = compact_board_from_fen(compact_fen)
            category, _ = categorize_outposts(compact_board, color)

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
    """Resolve cases where the same side+compact FEN has multiple labels."""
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
        # Tie-breaker: prefer larger category because outposts are rare and useful.
        df2 = df.sort_values(
            by=["side", "fen", "count", "category"],
            ascending=[True, True, False, False],
        )
        df2 = df2.drop_duplicates(subset=["side", "fen"], keep="first")
        return df2.reset_index(drop=True), num_conflicts

    raise ValueError("CONFLICT_POLICY must be 'majority', 'drop', or 'keep'.")


def filter_output_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Apply optional final frequency filtering."""
    if df.empty:
        return df

    if KEEP_ALL_CATEGORY_2:
        keep_mask = (df["category"] == 2) | (df["count"] >= MIN_COUNT_FOR_CATEGORY_0_OR_1)
    else:
        keep_mask = df["count"] >= MIN_COUNT_FOR_CATEGORY_0_OR_1

    return df[keep_mask].copy()


# =============================================================================
# Synthetic augmentation helpers
# =============================================================================

def compact_board_from_fen(board_fen: str) -> chess.Board:
    """Create a python-chess board from a board-only compact FEN."""
    board = chess.Board(None)
    board.set_board_fen(board_fen)
    return board


def canonical_compact_board(board: chess.Board, selected_color: chess.Color) -> chess.Board:
    """Re-apply the compact-FEN rule to any piece-placement board."""
    compact_fen = compact_board_fen_for_outpost(board, selected_color)
    return compact_board_from_fen(compact_fen)


def clone_piece_board(board: chess.Board) -> chess.Board:
    """Clone only piece placement. Turn/castling/check legality are irrelevant."""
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
    """Mirror a compact board left-right."""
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
    """Convert a white compact pattern into black, or black into white."""
    transformed = chess.Board(None)
    for square, piece in board.piece_map().items():
        transformed.set_piece_at(
            rank_flip_square(square),
            chess.Piece(piece.piece_type, opposite_color(piece.color)),
        )
    return transformed


def knight_candidate_destinations(
    board: chess.Board,
    square: chess.Square,
    selected_color: chess.Color,
) -> List[chess.Square]:
    """Return empty knight-jump destinations in the side's candidate outpost zone."""
    destinations: List[chess.Square] = []
    start_file = chess.square_file(square)
    start_rank = chess.square_rank(square)

    for df, dr in KNIGHT_OFFSETS:
        file_idx = start_file + df
        rank_idx = start_rank + dr
        if not in_bounds(file_idx, rank_idx):
            continue

        dest = chess.square(file_idx, rank_idx)
        if board.piece_at(dest) is not None:
            continue

        if is_advanced_knight_square(dest, selected_color):
            destinations.append(dest)

    return destinations


def pawn_candidate_destinations(
    board: chess.Board,
    square: chess.Square,
    color: chess.Color,
) -> List[chess.Square]:
    """Return conservative one-square forward/backward pawn shifts.

    These are small static pattern perturbations, not legal game history.
    The caller keeps the mutation only if the outpost label is recomputed and
    stays unchanged.
    """
    destinations: List[chess.Square] = []
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)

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
    """Make one small synthetic mutation of the compact board.

    Allowed mutations:
        - move one selected-side knight by a knight jump into the candidate zone
        - shift one pawn one square forward/backward if empty

    The caller must recompute the label and keep the sample only if the label is
    unchanged.
    """
    mutated = clone_piece_board(board)
    candidates = list(mutated.piece_map().items())
    rng.shuffle(candidates)

    for square, piece in candidates:
        destinations: List[chess.Square] = []

        if piece.piece_type == chess.KNIGHT and piece.color == selected_color:
            destinations = knight_candidate_destinations(mutated, square, selected_color)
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
    """Return n such that (current + n) / (total + n) >= threshold."""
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
    color = color_from_side_name(side)
    compact_fen = compact_board_fen_for_outpost(board, color)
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
    """Generate synthetic rows for one side/category using same-side seeds."""
    if n_needed <= 0 or seed_df.empty:
        return []

    color = color_from_side_name(side)
    existing_fens = set(working_df.loc[working_df["side"] == side, "fen"])
    new_rows: List[Dict[str, object]] = []

    def maybe_add_board(candidate_board: chess.Board) -> bool:
        candidate_board = canonical_compact_board(candidate_board, color)
        compact_fen = candidate_board.board_fen()
        if compact_fen in existing_fens:
            return False

        recomputed_category, _ = categorize_outposts(candidate_board, color)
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
    """Generate target-side rows by mimicking the opposite side's same category."""
    if n_needed <= 0 or opposite_seed_df.empty:
        return []

    target_color = color_from_side_name(target_side)
    existing_fens = set(working_df.loc[working_df["side"] == target_side, "fen"])
    new_rows: List[Dict[str, object]] = []

    def maybe_add_board(candidate_board: chess.Board) -> bool:
        candidate_board = canonical_compact_board(candidate_board, target_color)
        compact_fen = candidate_board.board_fen()
        if compact_fen in existing_fens:
            return False

        recomputed_category, _ = categorize_outposts(candidate_board, target_color)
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

    # 2) Optional tiny mutations of transformed opposite-side templates.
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
    output_side_names: Sequence[str],
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Add synthetic rows when a side/category is below the configured threshold."""
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_SYNTHETIC_AUGMENTATION:
        return df, report

    if not 0 < SYNTHETIC_MIN_CATEGORY_FRACTION < 1:
        raise ValueError("SYNTHETIC_MIN_CATEGORY_FRACTION must be between 0 and 1.")

    rng = random.Random(SYNTHETIC_RANDOM_SEED)
    working_df = df.copy()

    if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" not in working_df.columns:
        working_df["synthetic"] = False

    for side in output_side_names:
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
            if SYNTHETIC_USE_OPPOSITE_SIDE_MIMIC and len(new_rows) < n_needed:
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
    """Guarantee one row per side+FEN in the final output."""
    if df.empty or not DEDUPLICATE_FINAL_FENS:
        return df, 0

    before_unique_keys = len(df[["side", "fen"]].drop_duplicates())
    before_rows = len(df)

    work = df.copy()
    has_synthetic_col = "synthetic" in work.columns

    if not has_synthetic_col:
        work["synthetic"] = False

    # Collapse exact category duplicates first.
    # A collapsed row is synthetic only if all collapsed rows were synthetic.
    collapsed = (
        work.groupby(["side", "fen", "category"], as_index=False)
        .agg(
            count=("count", "sum"),
            synthetic=("synthetic", "all"),
        )
    )

    # Resolve remaining category conflicts for the same side+FEN.
    # Larger count wins; real row wins over synthetic; larger category wins final tie.
    collapsed = collapsed.sort_values(
        by=["side", "fen", "count", "synthetic", "category"],
        ascending=[True, True, False, True, False],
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
# Category downsizing / row cap
# =============================================================================

def downsize_large_categories(
    df: pd.DataFrame,
    output_side_names: Sequence[str],
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Cap any side/category group that is too large.

    This is intentionally side-specific and category-specific. For example,
    white category 0 and black category 0 are sampled independently.
    """
    report: List[Dict[str, object]] = []

    if df.empty or not ENABLE_CATEGORY_DOWNSIZING:
        return df, report

    if CATEGORY_DOWNSIZE_TARGET_ROWS <= 0:
        raise ValueError("CATEGORY_DOWNSIZE_TARGET_ROWS must be positive.")

    if CATEGORY_DOWNSIZE_THRESHOLD_ROWS <= 0:
        raise ValueError("CATEGORY_DOWNSIZE_THRESHOLD_ROWS must be positive.")

    output_parts: List[pd.DataFrame] = []
    output_sides_set = set(output_side_names)

    # Only cap selected output sides. If the opposite side was collected only
    # for mimic templates, leave it unchanged until it is removed before saving.
    for (side, category), group_df in df.groupby(["side", "category"], sort=True):
        before_rows = len(group_df)
        after_rows = before_rows
        downsized = False

        if side in output_sides_set and before_rows >= CATEGORY_DOWNSIZE_THRESHOLD_ROWS:
            after_rows = min(CATEGORY_DOWNSIZE_TARGET_ROWS, before_rows)
            group_df = group_df.sample(
                n=after_rows,
                random_state=(
                    CATEGORY_DOWNSIZE_RANDOM_SEED
                    + (0 if side == "white" else 10_000)
                    + int(category)
                ),
            )
            downsized = after_rows < before_rows

        output_parts.append(group_df)
        report.append({
            "side": side,
            "category": int(category),
            "before_rows": int(before_rows),
            "after_rows": int(after_rows),
            "removed_rows": int(before_rows - after_rows),
            "downsized": downsized,
        })

    if not output_parts:
        return df.copy(), report

    return pd.concat(output_parts, ignore_index=True), report


def print_downsize_report(report: Sequence[Dict[str, object]]) -> None:
    """Print a compact downsizing report."""
    if not report:
        print("Category downsizing disabled or no rows to downsize.")
        return

    report_df = pd.DataFrame(report)
    print(
        report_df
        .sort_values(["side", "category"])
        .to_string(index=False)
    )


# =============================================================================
# Output and summary
# =============================================================================

def output_side_names(side_setting: str) -> List[str]:
    side_clean = side_setting.lower().strip()
    if side_clean == "both":
        return ["white", "black"]
    if side_clean in {"white", "black"}:
        return [side_clean]
    raise ValueError("SIDE_TO_ANALYZE must be 'white', 'black', or 'both'.")


def save_outputs(df: pd.DataFrame, output_dir: Path, side_setting: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sides_to_save = output_side_names(side_setting)

    if side_setting == "both":
        if SAVE_SEPARATE_SIDE_FILES and not df.empty:
            for side in sides_to_save:
                side_df = df[df["side"] == side].copy()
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
        side = sides_to_save[0]
        single_df = df[df["side"] == side].copy()
        single_path = output_dir / f"{OUTPUT_PREFIX}_{side}.csv"
        single_df.to_csv(single_path, index=False)
        print(f"Saved {side} output: {single_path}")


def print_summary(
    df_raw: pd.DataFrame,
    df_final: pd.DataFrame,
    output_sides: Sequence[str],
    num_conflicts: int,
    synthetic_report: Optional[List[Dict[str, object]]] = None,
    duplicate_fens_removed: int = 0,
) -> None:
    print("\nComplete!")
    print(f"Unique side/FEN/category rows before conflict resolution: {len(df_raw):,}")
    print(f"Compact FEN label conflicts found: {num_conflicts:,}")
    print(f"Duplicate FEN rows removed before saving: {duplicate_fens_removed:,}")

    df_output = df_final[df_final["side"].isin(output_sides)].copy()
    print(f"Rows in final output: {len(df_output):,}")

    if not df_output.empty:
        print("\nFinal category counts by side:")
        print(
            df_output.groupby(["side", "category"])
            .size()
            .rename("rows")
            .reset_index()
            .sort_values(["side", "category"])
            .to_string(index=False)
        )

        if ADD_SYNTHETIC_FLAG_COLUMN and "synthetic" in df_output.columns:
            print("\nSynthetic rows added by side/category:")
            synthetic_counts = (
                df_output[df_output["synthetic"] == True]
                .groupby(["side", "category"])
                .size()
                .rename("synthetic_rows")
                .reset_index()
                .sort_values(["side", "category"])
            )
            if synthetic_counts.empty:
                print("None")
            else:
                print(synthetic_counts.to_string(index=False))

    if synthetic_report:
        print("\nSynthetic augmentation report:")
        print(pd.DataFrame(synthetic_report).to_string(index=False))

        if not df_output.empty:
            print("\nFinal total occurrence counts by side/category:")
            print(
                df_output.groupby(["side", "category"])["count"]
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
    collect_colors = colors_to_collect(side_setting)
    output_sides = output_side_names(side_setting)

    print("Outpost PGN builder")
    print("===================")
    print(f"SIDE_TO_ANALYZE: {SIDE_TO_ANALYZE}")
    print(f"Colors collected internally: {[color_name(c) for c in collect_colors]}")
    print(f"Output sides: {output_sides}")
    print(f"OPPONENT_PAWNS_IN_COMPACT_FEN: {OPPONENT_PAWNS_IN_COMPACT_FEN}")
    print(f"SYNTHETIC_MIN_CATEGORY_FRACTION: {SYNTHETIC_MIN_CATEGORY_FRACTION:.2%}")
    print(f"ENABLE_CATEGORY_DOWNSIZING: {ENABLE_CATEGORY_DOWNSIZING}")
    print(f"CATEGORY_DOWNSIZE_THRESHOLD_ROWS: {CATEGORY_DOWNSIZE_THRESHOLD_ROWS:,}")
    print(f"CATEGORY_DOWNSIZE_TARGET_ROWS: {CATEGORY_DOWNSIZE_TARGET_ROWS:,}")

    counter = process_pgn_files(PGN_FILES, collect_colors)
    df_raw = counter_to_dataframe(counter)

    df_resolved, num_conflicts = resolve_label_conflicts(df_raw)
    df_filtered = filter_output_rows(df_resolved)

    # First cap before synthetic augmentation. This prevents category 0 from
    # dominating the fraction calculation used by the synthetic-balancing step.
    df_downsized, pre_synthetic_downsize_report = downsize_large_categories(
        df_filtered,
        output_side_names=output_sides,
    )
    print("\nCategory downsizing report before synthetic augmentation:")
    print_downsize_report(pre_synthetic_downsize_report)

    df_augmented, synthetic_report = add_synthetic_samples_for_rare_categories(
        df_downsized,
        output_side_names=output_sides,
    )

    df_final, duplicate_fens_removed = remove_duplicate_fens(df_augmented)

    # Keep only selected side(s) for saving. Opposite side may have been collected
    # only as an internal mimic source.
    df_final = df_final[df_final["side"].isin(output_sides)].copy()

    # Final mandatory safety cap before sorting, saving, and printing summary.
    # This guarantees the saved CSVs obey the 80k side/category cap.
    df_final, final_downsize_report = downsize_large_categories(
        df_final,
        output_side_names=output_sides,
    )
    print("\nFinal pre-save category downsizing check:")
    print_downsize_report(final_downsize_report)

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
        output_sides=output_sides,
        num_conflicts=num_conflicts,
        synthetic_report=synthetic_report,
        duplicate_fens_removed=duplicate_fens_removed,
    )


if __name__ == "__main__":
    main()

"""
Visualize chess ML dataset rows one at a time.

This script opens a CSV dataset containing FEN positions and class labels, then
shows each row as a chessboard with row metadata. It supports compact board-only
FENs and full legal FENs.

Expected columns:
    fen       : board-only compact FEN or full legal FEN
    category  : integer class label; a column named label is also accepted

Optional columns:
    side          : white or black
    count         : occurrence count for the row
    raw_fen_count : number of raw FENs represented by the row
    synthetic     : whether the row was synthetically generated

Controls:
    Buttons: First, Previous, Next, Last
    Keyboard: right/n/space/enter = next; left/p/backspace = previous;
              home/end = first/last; s = save current board snapshot

Requires:
    pip install python-chess pandas matplotlib
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, TextBox
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================

# Default CSV path. Override with --csv when running from the command line.
CSV_FILE = Path("dataset.csv")

FEN_COLUMN = "fen"
CATEGORY_COLUMN = "category"  # Use "label" here if needed.
SIDE_COLUMN = "side"
COUNT_COLUMN = "count"
RAW_FEN_COUNT_COLUMN = "raw_fen_count"
SYNTHETIC_COLUMN = "synthetic"

# Optional filters. Use None to keep all rows.
FILTER_SIDE: Optional[str] = None  # "white", "black", or None
FILTER_CATEGORY: Optional[int] = None
FILTER_SYNTHETIC: Optional[bool] = None

# Navigation / loading options.
START_ROW = 0
MAX_ROWS: Optional[int] = None  # None = load all rows
SHUFFLE_ROWS = False
SHUFFLE_RANDOM_SEED = 42

# Board view:
#   "white" = standard White-at-bottom orientation
#   "black" = Black-at-bottom orientation
#   "side"  = selected side at bottom, based on the row's side column
BOARD_ORIENTATION = "white"
SHOW_COORDINATES = True

# Optional feature-specific label check. Keep False for a general viewer.
# Set True only when the CSV is a pawn-island dataset using categories:
#     0 = zero/one island, 1 = two islands, 2 = three or more islands.
ENABLE_PAWN_ISLAND_RECOMPUTE_CHECK = False

# Optional snapshot folder. Press "s" while viewing to save the current board PNG.
SNAPSHOT_DIR = Path("fen_dataset_snapshots")


# =============================================================================
# General category / display helpers
# =============================================================================

# Generic descriptions. Customize this dictionary for a specific feature if desired.
CATEGORY_DESCRIPTION: Dict[int, str] = {
    0: "class 0",
    1: "class 1",
    2: "class 2",
}

PIECE_TO_UNICODE: Dict[str, str] = {
    "r": "♜", "n": "♞", "b": "♝", "q": "♛", "k": "♚", "p": "♟",
    "R": "♖", "N": "♘", "B": "♗", "Q": "♕", "K": "♔", "P": "♙",
}


def board_from_fen_or_board_fen(fen: str) -> chess.Board:
    """Accept a full legal FEN or a board-only compact FEN."""
    fen_clean = str(fen).strip()

    try:
        return chess.Board(fen_clean)
    except ValueError:
        board = chess.Board(None)
        board.set_board_fen(fen_clean.split()[0])
        return board


def color_from_side(side: str) -> chess.Color:
    side_clean = str(side).lower().strip()
    if side_clean == "white":
        return chess.WHITE
    if side_clean == "black":
        return chess.BLACK
    raise ValueError(f"side must be 'white' or 'black', got: {side!r}")


def infer_side_from_fen(fen: str) -> str:
    """
    Infer side if the CSV has no side column.

    If the compact FEN contains only uppercase pieces, return white.
    If it contains only lowercase pieces, return black.
    Mixed or empty compact boards fall back to white because orientation is only
    a display choice.
    """
    board_text = str(fen).split()[0]
    piece_chars = [char for char in board_text if char.isalpha()]
    has_white = any(char.isupper() for char in piece_chars)
    has_black = any(char.islower() for char in piece_chars)

    if has_white and not has_black:
        return "white"
    if has_black and not has_white:
        return "black"
    return "white"


# =============================================================================
# Optional pawn-island check helpers
# =============================================================================


def pawn_file_groups(board: chess.Board, side: str) -> List[List[int]]:
    """Return connected pawn-file groups for the selected side."""
    color = color_from_side(side)
    occupied_files = sorted({
        chess.square_file(square)
        for square in board.pieces(chess.PAWN, color)
    })

    if not occupied_files:
        return []

    groups: List[List[int]] = [[occupied_files[0]]]
    for file_idx in occupied_files[1:]:
        if file_idx == groups[-1][-1] + 1:
            groups[-1].append(file_idx)
        else:
            groups.append([file_idx])

    return groups


def file_group_text(groups: Sequence[Sequence[int]]) -> str:
    """Format pawn-island file groups, e.g. a/b/c | f/g."""
    if not groups:
        return "none"
    return " | ".join("/".join(chr(ord("a") + file_idx) for file_idx in group) for group in groups)


def pawn_island_category_from_count(island_count: int) -> int:
    if island_count <= 1:
        return 0
    if island_count == 2:
        return 1
    return 2


def recompute_pawn_island_category_from_fen(fen: str, side: str) -> Tuple[int, int, List[List[int]]]:
    board = board_from_fen_or_board_fen(fen)
    groups = pawn_file_groups(board, side)
    island_count = len(groups)
    category = pawn_island_category_from_count(island_count)
    return category, island_count, groups


# =============================================================================
# Dataset loading
# =============================================================================


def detect_category_column(df: pd.DataFrame, requested_column: str) -> str:
    if requested_column in df.columns:
        return requested_column
    if "category" in df.columns:
        return "category"
    if "label" in df.columns:
        return "label"
    raise ValueError(
        f"Could not find category/label column. Available columns: {list(df.columns)}"
    )


def load_dataset(
    csv_file: Path,
    fen_column: str,
    category_column: str,
    side_column: str,
    filter_side: Optional[str],
    filter_category: Optional[int],
    filter_synthetic: Optional[bool],
    max_rows: Optional[int],
    shuffle_rows: bool,
    random_seed: int,
) -> Tuple[pd.DataFrame, str]:
    """Load and optionally filter the output dataset CSV."""
    if not csv_file.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_file}. Pass a dataset path with --csv."
        )

    df = pd.read_csv(csv_file)
    if fen_column not in df.columns:
        raise ValueError(f"FEN column {fen_column!r} not found. Columns: {list(df.columns)}")

    category_column = detect_category_column(df, category_column)

    # If no side column exists, infer a display side from the FEN. Most feature
    # builders include side, so this is mainly for older/simple text exports.
    if side_column not in df.columns:
        df[side_column] = df[fen_column].map(infer_side_from_fen)

    df[side_column] = df[side_column].astype(str).str.lower().str.strip()
    df[category_column] = df[category_column].astype(int)

    if filter_side is not None:
        df = df[df[side_column] == filter_side.lower().strip()].copy()

    if filter_category is not None:
        df = df[df[category_column] == int(filter_category)].copy()

    if filter_synthetic is not None and SYNTHETIC_COLUMN in df.columns:
        synthetic_as_bool = df[SYNTHETIC_COLUMN].astype(str).str.lower().isin({"true", "1", "yes"})
        df = df[synthetic_as_bool == bool(filter_synthetic)].copy()

    if shuffle_rows:
        df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if max_rows is not None:
        df = df.head(int(max_rows)).copy()

    if df.empty:
        raise ValueError("No rows left after loading/filtering the dataset.")

    return df, category_column


# =============================================================================
# Plotting
# =============================================================================


def orientation_for_row(row: pd.Series, side_column: str) -> str:
    orientation = BOARD_ORIENTATION.lower().strip()
    if orientation in {"white", "black"}:
        return orientation
    if orientation == "side":
        return str(row.get(side_column, "white")).lower().strip()
    raise ValueError("BOARD_ORIENTATION must be 'white', 'black', or 'side'.")


def display_xy(file_idx: int, rank_idx: int, orientation: str) -> Tuple[int, int]:
    """Map board square coordinates to display coordinates."""
    if orientation == "white":
        return file_idx, rank_idx
    if orientation == "black":
        return 7 - file_idx, 7 - rank_idx
    raise ValueError("orientation must be 'white' or 'black'.")


def square_color(file_idx: int, rank_idx: int) -> str:
    """Return square color using standard chessboard parity. a1 is dark."""
    return "#f0d9b5" if (file_idx + rank_idx) % 2 == 1 else "#b58863"


def add_coordinates(ax: plt.Axes, orientation: str) -> None:
    if not SHOW_COORDINATES:
        return

    files = list("abcdefgh")
    ranks = list("12345678")

    if orientation == "black":
        files = list(reversed(files))
        ranks = list(reversed(ranks))

    for x, file_label in enumerate(files):
        ax.text(x + 0.5, -0.18, file_label, ha="center", va="center", fontsize=10)
        ax.text(x + 0.5, 8.18, file_label, ha="center", va="center", fontsize=10)

    for y, rank_label in enumerate(ranks):
        ax.text(-0.18, y + 0.5, rank_label, ha="center", va="center", fontsize=10)
        ax.text(8.18, y + 0.5, rank_label, ha="center", va="center", fontsize=10)


def make_title(
    row: pd.Series,
    row_position: int,
    total_rows: int,
    fen_column: str,
    category_column: str,
    side_column: str,
) -> str:
    side = str(row.get(side_column, infer_side_from_fen(row[fen_column]))).lower().strip()
    category = int(row[category_column])
    fen = str(row[fen_column])

    count = row.get(COUNT_COLUMN, "")
    raw_fen_count = row.get(RAW_FEN_COUNT_COLUMN, "")
    synthetic = row.get(SYNTHETIC_COLUMN, "")

    category_text = CATEGORY_DESCRIPTION.get(category, f"class {category}")
    info_parts = [
        f"Row {row_position + 1:,}/{total_rows:,}",
        f"side={side}",
        f"category={category} ({category_text})",
    ]

    if count != "":
        info_parts.append(f"count={count}")
    if raw_fen_count != "":
        info_parts.append(f"raw_fen_count={raw_fen_count}")
    if synthetic != "":
        info_parts.append(f"synthetic={synthetic}")

    title = " | ".join(info_parts)

    if ENABLE_PAWN_ISLAND_RECOMPUTE_CHECK:
        try:
            recomputed_category, island_count, groups = recompute_pawn_island_category_from_fen(fen, side)
            status = "OK" if recomputed_category == category else "MISMATCH"
            title += (
                f"\nPawn-island check: islands={island_count}, files={file_group_text(groups)}, "
                f"recomputed_category={recomputed_category} [{status}]"
            )
        except Exception as exc:  # noqa: BLE001 - show visual-debug error in title
            title += f"\nPawn-island recompute failed: {exc}"

    title += f"\nFEN: {fen}"
    return title


def plot_board_row(
    ax: plt.Axes,
    row: pd.Series,
    row_position: int,
    total_rows: int,
    fen_column: str,
    category_column: str,
    side_column: str,
) -> None:
    """Draw one dataset row."""
    ax.clear()
    ax.set_aspect("equal")

    orientation = orientation_for_row(row, side_column)

    # Draw squares.
    for file_idx in range(8):
        for rank_idx in range(8):
            x, y = display_xy(file_idx, rank_idx, orientation)
            ax.add_patch(
                Rectangle(
                    (x, y),
                    1,
                    1,
                    facecolor=square_color(file_idx, rank_idx),
                    edgecolor="black",
                    linewidth=0.35,
                )
            )

    # Draw pieces from the compact or full FEN.
    fen = str(row[fen_column])
    board = board_from_fen_or_board_fen(fen)

    for square, piece in board.piece_map().items():
        file_idx = chess.square_file(square)
        rank_idx = chess.square_rank(square)
        x, y = display_xy(file_idx, rank_idx, orientation)
        symbol = PIECE_TO_UNICODE.get(piece.symbol(), piece.symbol())
        ax.text(x + 0.5, y + 0.5, symbol, fontsize=42, ha="center", va="center")

    add_coordinates(ax, orientation)

    ax.set_xlim(-0.35, 8.35)
    ax.set_ylim(-0.35, 8.35)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        make_title(row, row_position, total_rows, fen_column, category_column, side_column),
        fontsize=10,
        pad=14,
    )


# =============================================================================
# Interactive viewer
# =============================================================================


def run_viewer(df: pd.DataFrame, category_column: str, start_row: int) -> None:
    total_rows = len(df)
    current_index = max(0, min(int(start_row), total_rows - 1))

    fig, ax = plt.subplots(figsize=(8, 9))
    plt.subplots_adjust(bottom=0.18, top=0.78)

    def refresh() -> None:
        row = df.iloc[current_index]
        plot_board_row(
            ax=ax,
            row=row,
            row_position=current_index,
            total_rows=total_rows,
            fen_column=FEN_COLUMN,
            category_column=category_column,
            side_column=SIDE_COLUMN,
        )
        fig.canvas.draw_idle()

    def next_row(_event=None) -> None:
        nonlocal current_index
        current_index = (current_index + 1) % total_rows
        refresh()

    def previous_row(_event=None) -> None:
        nonlocal current_index
        current_index = (current_index - 1) % total_rows
        refresh()

    def first_row(_event=None) -> None:
        nonlocal current_index
        current_index = 0
        refresh()

    def last_row(_event=None) -> None:
        nonlocal current_index
        current_index = total_rows - 1
        refresh()

    def go_to_row(text: str) -> None:
        nonlocal current_index
        try:
            # User-facing row numbers are 1-based.
            requested = int(text.strip()) - 1
        except ValueError:
            return
        current_index = max(0, min(requested, total_rows - 1))
        refresh()

    def save_current_snapshot() -> None:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        row = df.iloc[current_index]
        side = str(row.get(SIDE_COLUMN, "side")).lower().strip()
        category = int(row[category_column])
        out_path = SNAPSHOT_DIR / f"row_{current_index + 1:06d}_{side}_cat{category}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved snapshot: {out_path}")

    def on_key_press(event) -> None:  # matplotlib key event
        if event.key in {"right", "n", " ", "enter"}:
            next_row()
        elif event.key in {"left", "p", "backspace"}:
            previous_row()
        elif event.key in {"home"}:
            first_row()
        elif event.key in {"end"}:
            last_row()
        elif event.key in {"s"}:
            save_current_snapshot()

    # Buttons.
    ax_first = plt.axes([0.08, 0.06, 0.11, 0.055])
    ax_prev = plt.axes([0.21, 0.06, 0.13, 0.055])
    ax_next = plt.axes([0.36, 0.06, 0.13, 0.055])
    ax_last = plt.axes([0.51, 0.06, 0.11, 0.055])
    ax_text = plt.axes([0.70, 0.06, 0.20, 0.055])

    button_first = Button(ax_first, "First")
    button_prev = Button(ax_prev, "Previous")
    button_next = Button(ax_next, "Next")
    button_last = Button(ax_last, "Last")
    text_box = TextBox(ax_text, "Go row ", initial=str(current_index + 1))

    button_first.on_clicked(first_row)
    button_prev.on_clicked(previous_row)
    button_next.on_clicked(next_row)
    button_last.on_clicked(last_row)
    text_box.on_submit(go_to_row)
    fig.canvas.mpl_connect("key_press_event", on_key_press)

    print("Viewer controls:")
    print("  Buttons: First / Previous / Next / Last")
    print("  Keyboard: right or n = next, left or p = previous, home/end, s = save PNG")
    print(f"Loaded rows: {total_rows:,}")

    refresh()
    plt.show()


# =============================================================================
# CLI + main
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize chess ML dataset FENs and labels row by row."
    )
    parser.add_argument("--csv", type=Path, default=CSV_FILE, help="Path to dataset CSV.")
    parser.add_argument("--start-row", type=int, default=START_ROW, help="0-based start row index.")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS, help="Maximum rows to load after filters.")
    parser.add_argument("--side", choices=["white", "black"], default=FILTER_SIDE, help="Optional side filter.")
    parser.add_argument("--category", type=int, default=FILTER_CATEGORY, help="Optional integer category filter.")
    parser.add_argument(
        "--synthetic",
        choices=["true", "false", "all"],
        default="all" if FILTER_SYNTHETIC is None else str(FILTER_SYNTHETIC).lower(),
        help="Optional synthetic filter.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        default=SHUFFLE_ROWS,
        help="Shuffle rows before viewing.",
    )
    parser.add_argument(
        "--orientation",
        choices=["white", "black", "side"],
        default=BOARD_ORIENTATION,
        help="Board orientation.",
    )
    parser.add_argument(
        "--pawn-island-check",
        action="store_true",
        default=ENABLE_PAWN_ISLAND_RECOMPUTE_CHECK,
        help="Enable optional pawn-island category recomputation check.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=SNAPSHOT_DIR,
        help="Directory for board snapshots saved with the s key.",
    )
    return parser.parse_args()


def main() -> None:
    global BOARD_ORIENTATION, ENABLE_PAWN_ISLAND_RECOMPUTE_CHECK, SNAPSHOT_DIR

    args = parse_args()
    BOARD_ORIENTATION = args.orientation
    ENABLE_PAWN_ISLAND_RECOMPUTE_CHECK = bool(args.pawn_island_check)
    SNAPSHOT_DIR = args.snapshot_dir

    if args.synthetic == "all":
        filter_synthetic = None
    else:
        filter_synthetic = args.synthetic == "true"

    df, category_column = load_dataset(
        csv_file=args.csv,
        fen_column=FEN_COLUMN,
        category_column=CATEGORY_COLUMN,
        side_column=SIDE_COLUMN,
        filter_side=args.side,
        filter_category=args.category,
        filter_synthetic=filter_synthetic,
        max_rows=args.max_rows,
        shuffle_rows=args.shuffle,
        random_seed=SHUFFLE_RANDOM_SEED,
    )

    print(f"Loaded file: {args.csv}")
    print(f"Columns: {list(df.columns)}")
    print("Category counts after filters:")
    print(
        df.groupby([SIDE_COLUMN, category_column])
        .size()
        .rename("rows")
        .reset_index()
        .to_string(index=False)
    )

    run_viewer(df=df, category_column=category_column, start_row=args.start_row)


if __name__ == "__main__":
    main()

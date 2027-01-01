# Chess Positional Feature ML and GM Move Prediction

**An experimental chess ML project that trains feature-specific CNN classifiers
for positional concepts and uses positional feature scores to study which
features predict grandmaster move choices when candidate moves have similar
Stockfish centipawn evaluations.**

---

## Project Overview

This project explores whether human-style chess positional features can
improve move prediction when engine evaluations are close. It has two parts:

**Part 1: Positional Feature ML.**
Build feature-specific datasets from PGN files. Train CNN classifiers to
detect positional concepts (doubled pawns, pawn islands, bad bishops, etc.)
from FENs.

**Part 2: Feature-Aware GM Move Prediction.**
Generate candidate moves with similar Stockfish CP scores. Compute positional
feature scores for each candidate. Test whether feature-aware scoring
predicts which move the grandmaster actually played, using pairwise logistic
regression on Stockfish-evaluated games from 4 grandmasters spanning
120 years of chess history.

The long-term goal is to build an explainable chess-evaluation system that
combines engine evaluation + positional feature scores + move-ranking
experiments against grandmaster games. Instead of treating the engine score
as the only signal, this project asks:

> When several candidate moves have similar centipawn evaluation,
> can positional features help identify the move a grandmaster actually chose?

## Headline Results

### Part 1: CNN Classifiers (12 models trained, 6 features x white/black)

| Feature           | White val. acc | Black val. acc | N classes |
|-------------------|---------------:|---------------:|----------:|
| double_pawns      | 99.96%         | 99.99%         | 3         |
| pawn_islands      | 99.98%         | 99.98%         | 3         |
| rook_open_file    | 99.98%         | 99.98%         | 3         |
| king_safety       | 99.89%         | 99.92%         | 3         |
| outpost_pieces    | 98.99%         | 98.68%         | 3         |
| bad_bishops       | 94.19%         | 94.06%         | 3         |

Validation accuracy ranges from 94.06% to 99.99% across the 12 models.
The accuracy gap reflects concept complexity: features defined by direct
board patterns (file-based features like doubled pawns and open files,
structural shelter like king safety) reach essentially perfect classification,
while features defined by piece-to-pawn relationships (bad bishops:
"a bishop restricted by its own pawns on the same color complex") plateau
around 94%.

Additional feature models can be added by extending the FEATURE_CONFIGS
table in train_chess_feature_cnn.py.

### Part 2: Pairwise Regression Across 4 Grandmasters

Per-phase pairwise logistic regression on hardcoded positional features:

| Phase       | Andersson       | Anand           | Capablanca      | Rubinstein      |
|-------------|----------------:|----------------:|----------------:|----------------:|
| Opening     | 70.3% ± 4.5     | 65.1% ± 1.1     | 64.0% ± 3.9     | 66.2% ± 3.1     |
| Middlegame  | 59.3% ± 4.0     | 61.0% ± 1.4     | 62.1% ± 3.3     | 64.0% ± 1.4     |
| Endgame     | 57.9% ± 3.7     | 62.1% ± 3.0     | 59.6% ± 2.2     | 60.4% ± 3.4     |
| Combined    | **63.8% ± 1.2** | **62.5% ± 0.9** | **61.2% ± 3.0** | **64.5% ± 2.4** |

Evaluated under grouped 5-fold CV by game ID. Mean combined: 63.0% (vs 50% baseline).
Random baseline = 50% (by construction after symmetric expansion of move pairs).
CP-only baseline on the CP-balanced dataset = 49.53%, confirming the
positional signal is independent of raw centipawn evaluation.

Four findings replicate across all 4 GMs spanning 120 years:
- King safety dominates opening (W_ks_self = +0.33 to +0.80 across players);
  fades to near-zero in endgame.
- King centralization peaks in middlegame; sign flips from opening
  (often negative, exposed king) to middlegame and endgame (positive,
  active king).
- Doubled pawns and passed pawns dominate the endgame, with weights
  2-4x their middlegame magnitudes.
- Per-player weight magnitudes reflect known stylistic differences:
  Capablanca's middlegame passed-pawn weight (+1.24) is the largest
  passed-pawn weight across all 4 players, consistent with his renowned
  endgame-conversion technique. Rubinstein's endgame is the most cleanly
  predictable of all 4 players (63.1%), consistent with his classical
  endgame-master reputation.

One counterintuitive replicated finding: a state-based "prophylactic pawn"
count (flank pawns on rank 3/6) receives a negative weight across all 4 GMs.
Likely the feature detects weakened wing structure more often than actual
prophylaxis. Reported honestly rather than removed post-hoc.

## Research Motivation

Stockfish centipawn evaluation is very strong, but many positions contain
several reasonable candidate moves with similar CP values:
```
Move A: +0.32
Move B: +0.29
Move C: +0.27
```

Pure engine score does not clearly explain why a grandmaster preferred one
move over another. This project investigates whether positional concepts
(pawn structure, outposts, rook activity, king safety) provide additional
explanatory power.

The key hypothesis:
> When candidate moves have similar engine evaluations, human-style
> positional features may help predict the grandmaster's move.

---

## Part 1: Positional Feature ML

### Goal

Part 1 trains feature-specific classifiers that recognize positional concepts
from simplified FEN positions. Rather than training one black-box model to
choose a move directly, the project decomposes chess understanding into
smaller classification tasks:
- Can the model detect doubled pawns?
- Can the model detect pawn islands?
- Can the model detect bad bishops?
- Can the model detect knight outposts?
- Can the model detect rooks on open files?
- Can the model detect weak king safety?

Each feature is trained separately for White and Black.

### Workflow

```
PGN games
   |
   v
Feature-specific PGN builder
   |
   v
Compact labeled FEN CSV
   |
   v
FEN-to-tensor dataset converter
   |
   v
Balanced NPZ training dataset
   |
   v
Multi-feature CNN trainer
   |
   v
Trained feature classifier + reports + plots
```

### Implemented Feature Set

**1. Double Pawns.** Files where the selected side has two or more pawns.
Classes: 0 = no doubled files, 1 = one doubled file, 2 = two or more.

**2. Pawn Islands.** Groups of pawns on adjacent files.
Classes: 0 = one island, 1 = two islands, 2 = three or more islands.

**3. Bad Bishops.** Bishops restricted by the selected side's own pawn
structure (own pawns on the same color complex as the bishop).
Classes: 0 = none, 1 = one bad bishop, 2 = two bad bishops.

**4. Rook on Open File.** Rooks placed on open files (no own pawns).
Classes: 0 = none, 1 = one rook on open file, 2 = two rooks on open files.

**5. Outpost Pieces.** Pieces on strong outpost squares: advanced, protected
by own pawn, not attacked by opponent pawns now or by simple pawn advances.
Classes: 0 = none, 1 = one outpost piece, 2 = two or more.

**6. King Safety.** Structural king safety based on pawn shelter (ignores
castling rights, enemy pieces, and tactical threats).
Classes: 0 = relatively safe, 1 = moderate or unclear, 2 = unsafe.

### Tensor Encoding

8 x 8 signed integer tensor:
```
 0 = empty square

White:                   Black:
 P =  1                   p = -1
 N =  2                   n = -2
 B =  3                   b = -3
 R =  4                   r = -4
 Q =  5                   q = -5
 K =  6                   k = -6
```

The signed encoding preserves black-side datasets correctly. The CNN
trainer accepts either (N, 8, 8) integer tensors or (N, 8, 8, 12) one-hot
tensors; integer inputs are auto-converted to one-hot.

### Architecture

```
Input: 8 x 8 x 12 (12 channels: 6 white pieces + 6 black pieces)

Conv2D(128, 3x3, padding='same') -> BatchNorm -> ReLU -> MaxPool(2x2)
Conv2D(128, 7x7, padding='same') -> BatchNorm -> ReLU -> MaxPool(2x2)
Conv2D(256, 3x3, padding='same') -> BatchNorm -> ReLU
Conv2D(256, 7x7, padding='same') -> BatchNorm -> ReLU

Flatten -> Dense(256) -> Dropout(0.3) -> Dense(128) -> Dropout(0.3)
        -> Dense(N_classes, softmax)
```

Multi-scale kernel sizes (3x3 for local pawn alignment, 7x7 for board-wide
structure) capture both fine and coarse positional patterns. Total
parameters: ~4.6M. Trained model size: ~53 MB (~4.4 MB as TFLite).

### Training Configuration

| Setting | Value |
|---------|------:|
| Optimizer | Adam |
| Learning rate | 0.0003 (5e-5 for outpost_pieces_white) |
| Batch size | 36 |
| Epochs | Up to 30, early stopping patience 5 |
| Validation split | 20% (stratified, split before any augmentation) |
| Class weights | Per-feature, custom (see FEATURE_CONFIGS) |
| Augmentation | Horizontal mirror on training only |
| Random state (split) | 111 |

Validation data is never augmented (prevents leakage). Class weights are
feature-specific: e.g., {0: 1.0, 1: 1.5, 2: 4.0} for bad_bishops, where
class 2 is genuinely rarer.

### Key Engineering Decisions

**Input simplification.** Each feature's tensor encoding keeps only the
pieces relevant to that feature (pawns-only for pawn-doubling and
pawn-islands; bishops + pawns for bad-bishops). This was a key design
choice for reducing noise the model has to learn around.

**Stratified balancing in preprocessing.** Training distributions are
balanced 1:1:1 across classes (e.g., 64k/64k/64k for the rook_open_file
white dataset; 76,892 per class for bad_bishops_white). Validation
preserves natural class proportions.

**Train/val split before augmentation.** All augmentation is applied to
training data only, after the split, so the validation accuracy numbers
are not inflated by augmentation overlap.

### Why Bad Bishops Underperforms

Bad bishops is the only feature in the set whose accuracy plateaus at
~94%, while every other feature reaches >98%. This is chess-meaningful,
not a bug:
- Doubled pawns: detected by counting per-file pawn counts. CNN finds
  this in early conv layers, ~100% accuracy.
- Pawn islands: detected by horizontal pawn adjacency patterns. CNN
  learns this from local conv kernels, ~100% accuracy.
- Rook on open file: detected by per-file pawn-presence + rook location.
  CNN combines two channels at a single file, ~100% accuracy.
- King safety: detected by pawn shelter around king. Local pattern, ~99.9%.
- Outpost pieces: detected by piece position + pawn protection + pawn
  attack zones. More relational, ~99% accuracy.
- Bad bishops: requires relating bishop square color to majority of own
  pawns' square colors AND checking which diagonals are blocked. Truly
  relational pattern, ~94% accuracy.

The accuracy hierarchy reflects how local vs. relational each chess
concept is. Bad bishops is intrinsically harder for a static-position
classifier because the concept is defined by piece-pawn relationships
across the board, not by isolated patterns.

### Part 1 Scripts

```
build_outpost_dataset.py             # PGN -> compact labeled FEN CSV (per feature)
build_double_pawns_dataset.py
build_pawn_islands_dataset.py
build_bad_bishops_dataset.py
build_rook_open_file_dataset.py
build_king_safety_dataset.py

prepare_fen_tensor_dataset.py        # CSV -> balanced .npz training data
train_chess_feature_cnn.py           # train CNN on one feature/side
```

The dataset builders read PGN files, replay every mainline position, build
side-specific compact board-only FENs, count repeated compact positions,
resolve label conflicts, remove duplicates, and add conservative synthetic
rows for rare categories. Output CSV columns: side, fen, category, count,
synthetic.

prepare_fen_tensor_dataset.py converts CSV output into a final balanced .npz
file for CNN training. train_chess_feature_cnn.py auto-derives expected
dataset paths from feature ID and side, e.g.
data/npz/double_pawns_white_balanced.npz.

---

## Part 2: Feature-Aware GM Move Prediction

### Goal

Part 2 tests whether positional feature scores improve prediction of
grandmaster moves when multiple candidate moves have similar engine
evaluation. Instead of asking only "can a model detect a positional
feature?", Part 2 asks "do positional features help explain which move a
grandmaster chose?"

### Current Method

The current Part 2 method uses **hardcoded** feature-score functions
(integration with Part 1's trained CNNs is planned future work). The set
of hardcoded features is broader than the 6 Part 1 features in order to
give the regression a more complete view of each position. Hardcoded
features used in regression:

| Short  | Feature                          |
|--------|----------------------------------|
| `ks`   | King safety (pawn shield)        |
| `rok`  | Rooks on open files              |
| `cr`   | Connected rooks                  |
| `mob`  | Piece mobility (continuous)      |
| `dp`   | Doubled pawns                    |
| `cou`  | Central outposts                 |
| `kct`  | King centralization              |
| `psp`  | Passed pawns                     |
| `pro`  | Prophylactic pawn proxy          |

Additional features computed but not used in the headline regression:
bad bishops, pawn islands, outposts, space advantage. They are available
in features.py for ablation experiments.

The 6 features overlapping with Part 1 (`dp`, `bb`, `pi`, `rok`, `out`, `ks`)
will be the first ones swapped from hardcoded to CNN-predicted in future
ML-integrated Part 2.

### Workflow

For each grandmaster move in the dataset, the pipeline:

1. Reads the position before the GM move.
2. Queries Stockfish at MultiPV=5 (~0.5 sec/position) to find up to 4
   alternative candidate moves.
3. Keeps alternatives with similar CP scores (|delta_CP| <= 30).
4. Builds GM-vs-alt **move pairs**: each pair has the GM's actual move on
   one side and a CP-equivalent alternative on the other.
5. Computes positional feature scores for the position after each move
   (currently hardcoded; CNN-based in future).
6. Symmetrically expands each pair into two training rows (+delta labeled
   "GM direction", -delta labeled "alt direction").
7. Trains pairwise logistic regression to predict which side of the pair
   the GM actually played.

### Methodology Details

**CP-balancing.** Without intervention, the centipawn evaluation alone
predicts ~70% of GM choices. To isolate positional signal, the dataset
is stratified-balanced on |delta_CP| in 3-cp bins so mean delta_CP is
approximately 0. The CP-only baseline drops to 49.53% post-balancing,
confirming CP carries no residual signal in the balanced data.

**Min-signal filter.** Pairs where the sum of |positional feature deltas|
is below 2 are excluded. Rationale: when two candidate moves produce
structurally near-identical positions, no positional model can distinguish
them; these pairs are out-of-scope for the hypothesis being tested.

**Per-phase split.** The balanced dataset is partitioned into Opening
(ply 20-40), Middlegame (ply 40-70), and Endgame (ply 70+). A separate
regression is trained on each subset. This reveals chess-meaningful weight
differences a pooled model averages away.

**Symmetric expansion.** Each (GM, alt) pair becomes two training rows:
features +delta labeled 1 (GM direction) and -delta labeled 0 (alt
direction). 80/20 train/test split, random_state=42, negligible L2
regularization (C=1e10).

### Pairs After Filtering

| Player     | Pairs after balancing | Pairs after min-signal=2 |
|------------|----------------------:|-------------------------:|
| Andersson  | 15,694                | 3,551                    |
| Anand      | 74,544                | 16,050                   |
| Capablanca | 11,092                | 2,781                    |
| Rubinstein | 16,706                | 4,086                    |

### Part 2 Scripts

```
extract_gm_fens.py                # PGN -> FEN extraction
build_pairs.py                    # Stockfish-driven move pair generation
features.py                       # hardcoded positional features
train_regression_full.py          # full pipeline (extracts features + regression)
add_move_features.py              # adds move-based features (king move, prophylaxis)
add_self_features.py              # white/black -> GM-perspective collapse
balance_delta_cp.py               # stratified CP-balancing
train_regression_by_phase.py      # per-phase regression (headline result)
```

---

## Repository Structure

```
chess-positional-feature-ml/
|
|-- README.md
|-- requirements.txt
|
|-- part1_cnn_classifiers/
|   |-- build_outpost_dataset.py
|   |-- build_double_pawns_dataset.py
|   |-- build_pawn_islands_dataset.py
|   |-- build_bad_bishops_dataset.py
|   |-- build_rook_open_file_dataset.py
|   |-- build_king_safety_dataset.py
|   |-- prepare_fen_tensor_dataset.py
|   |-- train_chess_feature_cnn.py
|   |-- models/                          # trained .keras files (12 models)
|   |-- reports/                         # training reports per feature
|   `-- plots/                           # training curves, confusion matrices
|
|-- part2_gm_weights/
|   |-- extract_gm_fens.py
|   |-- build_pairs.py
|   |-- features.py
|   |-- train_regression_full.py
|   |-- add_move_features.py
|   |-- add_self_features.py
|   |-- balance_delta_cp.py
|   |-- train_regression_by_phase.py
|   |-- data/
|   |   `-- sample_pairs.csv             # 100-row sample for end-to-end testing
|   `-- results/
|       |-- andersson_results.txt
|       |-- anand_results.txt
|       |-- capablanca_results.txt
|       `-- rubinstein_results.txt
|
`-- docs/
    |-- feature_definitions.md
    `-- experiment_design.md
```

---

## Reproducing the Results

### Requirements

```
python >= 3.8
pip install python-chess pandas numpy scikit-learn tensorflow tqdm
```

Stockfish binary required for Part 2:
https://stockfishchess.org/download/

### Part 1 (CNN training)

```bash
# 1. Build dataset from PGNs (per feature/side)
python build_outpost_dataset.py --pgn <pgns_dir> --side white \
                                --out outposts_white.csv

# 2. Convert CSV -> balanced NPZ
python prepare_fen_tensor_dataset.py --in outposts_white.csv \
                                     --out outpost_pieces_white_balanced.npz

# 3. Train CNN (configured via SELECTED_FEATURE_ID, FEATURE_SIDE in script)
python train_chess_feature_cnn.py
```

### Part 2 (Pairwise regression)

For a single grandmaster (example: Andersson):

```bash
# 1. Extract FENs
python extract_gm_fens.py --mode pgn --pgn-dir ./pgns \
                         --players Andersson --out gm_fens_andersson.csv

# 2. Build move pairs via Stockfish (~6 hours for ~45k FENs)
python build_pairs.py --in gm_fens_andersson.csv \
                     --out gm_pairs_andersson.csv \
                     --stockfish /path/to/stockfish

# 3. Compute positional features
python train_regression_full.py --in gm_pairs_andersson.csv \
                                --features all \
                                --out-features gm_pairs_andersson_with_features.csv

# 4. Add move-based features
python add_move_features.py --in gm_pairs_andersson_with_features.csv \
                           --out gm_pairs_andersson_with_features.csv

# 5. Collapse to GM perspective
python add_self_features.py --in gm_pairs_andersson_with_features.csv \
                           --out gm_pairs_andersson_self.csv

# 6. Stratified CP-balancing
python balance_delta_cp.py --in gm_pairs_andersson_self.csv \
                          --out gm_pairs_andersson_balanced.csv --drop-ties

# 7. Per-phase regression -> headline accuracy + weights
python train_regression_by_phase.py \
    --in gm_pairs_andersson_balanced.csv \
    --features delta_cp,delta_ks_self,delta_rok_self,delta_cr_self,delta_mob_self,delta_dp_self,delta_cou_self,delta_kct_self,delta_psp_self,delta_pro_self \
    --min-signal 2
```

---

## Honest Scope and Limitations

- **Part 2 currently uses hardcoded feature functions, not CNN predictions.**
  Integrating Part 1's trained CNNs into Part 2's regression pipeline is
  planned future work. The two parts share chess concepts but operate on
  independent pipelines today.

- The regression study predicts choices between **CP-equivalent move pairs
  only** (Stockfish evaluations within +/-30 cp). It is not an attempt to
  build a stronger chess engine.

- Hardcoded positional features hit a natural ceiling around 65-72% on
  this task. Concrete tactical calculation, long-term planning, and
  opening preparation are not captured by any feature in the current
  pipeline.

- Part 1 accuracy varies meaningfully by feature complexity (94% for
  bad_bishops vs >99.9% for doubled_pawns). The lower-accuracy features
  reflect intrinsic concept complexity, not training issues.

- The simplified king-safety classifier ignores castling rights, enemy
  pieces, and tactical threats; it's a structural pawn-shelter proxy,
  not a complete king-safety evaluator.

---

## Future Work

**Near-term:**
- Replace hardcoded Part 2 features (`dp`, `bb`, `pi`, `rok`, `out`, `ks`)
  with CNN-predicted versions from Part 1's trained classifiers.
- Compare CP-only ranking vs CP + hardcoded features vs CP + ML features.
- Add per-feature ablation tests.
- Expand the Part 1 feature set (connected_rooks, piece_mobility,
  space_advantage are scaffolded in the trainer).

**Longer-term:**
- Train Part 1 classifiers on more diverse position datasets to test
  generalization beyond grandmaster games.
- Replace the binary pairwise framing with multi-move candidate ranking
  (top-1 / top-3 accuracy, mean GM rank).
- Build a move selector that combines Stockfish CP + learned positional
  weights to play moves that are both strong and human-interpretable.

The final planned scoring formula:
```
final_score =
    stockfish_cp
  + w1 * ML_double_pawn_delta
  + w2 * ML_pawn_island_delta
  + w3 * ML_bad_bishop_delta
  + w4 * ML_rook_open_file_delta
  + w5 * ML_outpost_delta
  + w6 * ML_king_safety_delta
  + (additional hardcoded feature terms)
```

This would allow explanations like:
> "The GM move was not the top CP move, but it improved outpost score,
> kept king safety stable, and avoided creating a bad bishop. Another
> candidate had similar CP, but worsened pawn structure and king safety."



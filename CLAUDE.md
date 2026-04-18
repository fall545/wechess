# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

WeChess is a Chess Reinforcement Learning environment with:
- Self-play RL training infrastructure
- Supervised pretraining from Lichess PGN datasets
- Web-based game trajectory visualization (FastAPI)
- Multiple player backends: neural network (AI), Stockfish, random, human

## Commands

### Install dependencies
```bash
pip install numpy torch tensorboard chess fastapi "uvicorn[standard]" tqdm zstandard
```

### Supervised pretraining
```bash
python pretraining.py

```
Reads from `data/lichess_db_standard_rated_2016-03.pgn.zst`, saves checkpoints to `saved11/`, TensorBoard logs to `runs11/`.

### Evaluation
```bash
python eval.py          # AI vs Stockfish at various skill levels
```


### View training metrics
```bash
tensorboard --logdir runs11/
```

## Architecture

### Board Representation (`chess_utils.py`)
`ChessState` encodes the board as 13-channel 8×8 tensors (channels 0–5: own pieces, 6–11: opponent pieces, 12: turn). History of 5 consecutive positions yields 65 total channels. All operations use "current player perspective" — the board is always flipped for black.

`MoveEncoderDecoder` maps legal moves to a 73×8×8 action space:
- Channels 0–55: queen-style moves (8 directions × 7 distances)
- Channels 56–63: knight moves
- Channels 64–72: pawn promotions

### Neural Network (`model.py`)
`ChessNet`: Conv2d backbone → 14 residual blocks → actor head (73-channel policy) + critic head (scalar value via Tanh). Inference levels 0–4 range from greedy argmax (0) to lightweight MCTS (4). Uses `torch.compile()` and `torch.amp.autocast('cuda', dtype=torch.bfloat16)`.

Checkpoint format: `{'model_state_dict', 'optimizer_state_dict', 'global_step'}`. When loading compiled-model checkpoints, `_orig_mod.` prefix is stripped automatically.

### Game Environment (`Wrapper.py`)
- `ChessWrapper`: runs a complete game between two player instances, returns `(result, trajectory)`
- `ChessEnv`: RL environment with shaped rewards (win/loss/draw + piece captures + check bonus + center control − action penalty)

### Player Interface (`players.py`)
All players implement `.policy(board, state_tensor) → chess.Move`. Available types: `RandomPlayerWrapper`, `AIPlayerWrapper`, `StockfishPlayerWrapper`, `MixPlayerWrapper`, `HumanPlayerWrapper`.

### Data Pipeline (`loader.py`)
Async multi-threaded loader: 4 parallel file readers → queue → batches of preprocessed `.npz` files. Producer/consumer pattern — do not call `next()` synchronously without checking queue.

## Key Conventions

- **Device detection**: `torch.cuda` → `mps` → `cpu` auto-selection at top of training scripts.
- **Checkpoint directories**: `saved2/` (older runs), `saved11/` (current), `inermedia/` (mid-run saves).
- **Evaluation cadence**: every 10 training batches — 100 rounds vs. random, 10 rounds vs. Stockfish skill-level 2.
- **Reward values**: win=0.8, draw=-0.8, loss=-0.4; piece capture rewards vary by type; action penalty per move.
- **Perspective invariance**: the neural net always sees the board from the active player's view; `MoveEncoderDecoder` handles flipping for black.

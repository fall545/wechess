# WeChess

WeChess is an experimental chess engine built with PyTorch and `python-chess`. It combines supervised learning from PGN games with Proximal Policy Optimization (PPO), and uses a residual policy-value network inspired by AlphaZero-style chess agents.

> **Project status:** research prototype. Training scripts currently assume a CUDA environment and locally prepared datasets/checkpoints. Pretrained weights are not included in this repository.

## Features

- Policy-value network with a shared residual backbone
- Board history encoded from the side-to-move perspective
- AlphaZero-style `73 x 8 x 8` move representation (4,672 actions)
- Supervised pretraining from compressed Lichess PGN data
- Distributed PPO training with multiprocessing rollout workers and PyTorch DDP
- Random, neural-network, Stockfish, mixed, and human player implementations
- TensorBoard metrics and checkpoint support

## Architecture

### Board representation

`ChessState` represents each position with 13 planes:

- 6 planes for the current player's pieces
- 6 planes for the opponent's pieces
- 1 side-to-move plane

With the default history length of five positions, the network input has shape `65 x 8 x 8`. Positions are normalized to the current player's perspective.

### Action representation

`MoveEncoderDecoder` maps chess moves into 73 move planes:

- 56 queen-style moves: 8 directions x 7 distances
- 8 knight moves
- 9 underpromotions

Together with the origin square, this produces an action space of `73 x 8 x 8 = 4,672` entries. Illegal actions are masked before sampling or selection.

### Neural network

`ChessNet` contains:

- A convolutional input block
- A configurable residual backbone
- A policy head that predicts move logits
- A value head that estimates the position in `[-1, 1]`

The default architecture in `config.yaml` uses 512 hidden channels, 20 residual blocks, and a 512-unit value MLP.

## Requirements

- Python 3.10 or later
- PyTorch
- CUDA-capable GPU(s) for the current training scripts
- Stockfish for engine evaluation or Stockfish-based opponents

Install the Python dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install tqdm PyYAML zstandard
```

Install Stockfish separately and make sure the `stockfish` executable is available on `PATH`, or pass its path to `StockfishPlayerWrapper`.

## Data Preparation

Download a standard-rated Lichess PGN archive from the [Lichess open database](https://database.lichess.org/) and place it under `data/`. The preprocessing code expects a Zstandard-compressed PGN file and writes chunked NumPy archives containing:

- `states`: board-history tensors
- `actions`: encoded move indices
- `values`: game outcomes used as value targets

The current dataset paths are set directly in `preprocess_dataset.py`. Update the call near the bottom of that file to match your archive and output directory, then run:

```bash
mkdir -p data/processed
python preprocess_dataset.py
```

The loader currently expects chunks named `data/processed/_1200000.npz` through `data/processed/_45600000.npz` in increments of 1,200,000. Adjust `NUMS`, `PRE`, and `TAIL` in `loader.py` when using a different dataset layout.

Datasets, generated `.npz` files, checkpoints, and TensorBoard runs are intentionally excluded from Git.

## Supervised Pretraining

Before training, review the dataset and output paths in `pretraining.py`. The current script uses CUDA, compiles the model with `torch.compile`, reads batches from `loader.py`, and periodically evaluates against random and Stockfish opponents.

```bash
mkdir -p saved inermedia runs
python pretraining.py
```

Monitor training with:

```bash
tensorboard --logdir runs
```

Checkpoints contain the model state, optimizer state, and training step. The training script automatically resumes from `saved/checkpoint_train.pt` when it exists.

## PPO Training

Configure the `ppo` section in `config.yaml`, especially:

- `world_size`: number of CUDA GPUs used by DDP
- `num_workers`: parallel rollout processes
- `rollout_steps`: samples collected per worker and rollout
- `opponent_type`: `random`, `stockfish`, or `self`
- Checkpoint and TensorBoard output directories

Set `model.checkpoint_path` to an existing checkpoint before starting, because the configuration loader validates that file on startup.

```bash
python RL.py
```

PPO checkpoints are written to `intermediaRL/`, while run metadata is written to the configured TensorBoard directory.

## Evaluation

`eval.py` evaluates a checkpoint against Stockfish. By default, `AIPlayerWrapper` looks for `saved2/checkpoint_train.pt`; either place a compatible checkpoint there or pass another path in code.

```bash
python eval.py
```

A minimal custom evaluation looks like this:

```python
from eval import eval_simple
from players import AIPlayerWrapper, StockfishPlayerWrapper

ai = AIPlayerWrapper(
    checkpoint_path="saved/checkpoint_train.pt",
    inference_level=2,
    device="cuda",
)
stockfish = StockfishPlayerWrapper(skill_level=2)

try:
    results = eval_simple(ai, stockfish, rounds=10, device="cuda")
    print(results)
finally:
    stockfish.close()
```

The implemented inference modes are:

- `0`: greedy legal move
- `1`: policy sampling with additional random exploration
- `2`: policy sampling

Inference levels `3` and `4` are placeholders in the current model implementation and should not be used yet.

## Project Structure

```text
.
|-- model.py                 # Residual policy-value network and checkpoints
|-- chess_utils.py           # Board-state and move encoding
|-- players.py               # AI, Stockfish, random, mixed, and human players
|-- Wrapper.py               # Match runner and reinforcement-learning environment
|-- preprocess_dataset.py    # PGN-to-NPZ preprocessing pipeline
|-- loader.py                # Asynchronous training-data loader
|-- pretraining.py           # Supervised training loop
|-- RL.py                    # Distributed PPO training
|-- eval.py                  # Stockfish evaluation helpers
|-- config.py                # YAML configuration loader
|-- config.yaml              # Model, engine, and PPO settings
`-- sample.ipynb             # Experimental notebook
```

## Known Limitations

- Training and preprocessing paths are currently configured in source files rather than through a CLI.
- The supervised training path assumes CUDA and bfloat16 support.
- The default evaluation checkpoint is not distributed with the repository.
- MCTS and higher inference levels are not implemented.
- Automated tests and packaged releases are not available yet.

## License

Licensed under the [Apache License 2.0](LICENSE).

# Chessbot

A neural network chess engine trained through self-play. Uses a policy-value network architecture inspired by AlphaZero.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install torch chess numpy
```

## Usage

Train a new model:
```bash
python main.py train --games 100 --epochs 10 --save my_model
```

Play against a saved model:
```bash
python main.py play models/my_model.pt --color white
```

Evaluate models with Elo:
```bash
python main.py eval --games 20
```

List saved models:
```bash
python main.py list
```

## Structure

- `main.py` — CLI entry point
- `model.py` — Neural network architecture
- `board_encoding.py` — Board to tensor conversion, move indexing
- `move_selection.py` — Policy masking and move sampling
- `training.py` — Self-play and training loop
- `model_io.py` — Save/load/list models
- `elo.py` — Elo evaluation between models
- `play.py` — Interactive terminal UI

## Architecture

The network takes a 782-element input vector (12 piece planes × 64 squares + 7 game state features) and outputs:

- **Policy head** — 4672 logits representing move probabilities
- **Value head** — Single scalar in [-1, 1] estimating position evaluation

Training uses self-play games with outcomes as value targets and cross-entropy on played moves for policy.

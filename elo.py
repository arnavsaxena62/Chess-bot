# Elo evaluation system
# Runs matchups between saved models and computes Elo ratings
# Uses standard Elo expected score formula with K=32

import os
import json
import chess
from model_io import load_model
from move_selection import select_move


def play_game(model_a, model_b, temperature=0.5, max_moves=200):
    board = chess.Board()
    while not board.is_game_over() and board.fullmove_number < max_moves:
        if board.turn == chess.WHITE:
            move, _ = select_move(model_a, board, temperature=temperature)
        else:
            move, _ = select_move(model_b, board, temperature=temperature)
        board.push(move)
    return board.result()


def compute_elo(results, k=32):
    names = set()
    for r in results:
        names.add(r[0])
        names.add(r[1])

    ratings = {name: 1500.0 for name in names}

    for r in results:
        p1, p2, score = r
        rp1 = ratings[p1]
        rp2 = ratings[p2]
        ep1 = 1.0 / (1.0 + 10 ** ((rp2 - rp1) / 400))
        ep2 = 1.0 - ep1
        ratings[p1] += k * (score - ep1)
        ratings[p2] += k * ((1 - score) - ep2)

    return ratings


def elo_eval(models_dir="models", games=20, temperature=0.5):
    if not os.path.exists(models_dir):
        print("No models directory found.")
        return

    files = [f for f in os.listdir(models_dir) if f.endswith(".pt")]
    if len(files) < 2:
        print("Need at least 2 saved models to evaluate.")
        return

    print(f"\nEvaluating {len(files)} models ({games} games each matchup)")
    print("-" * 50)

    models = {}
    for f in files:
        fpath = os.path.join(models_dir, f)
        models[f] = load_model(fpath)

    results = []
    matchups = []
    for i, f1 in enumerate(files):
        for j, f2 in enumerate(files):
            if i != j:
                matchups.append((f1, f2))

    total = len(matchups)
    for idx, (f1, f2) in enumerate(matchups):
        wins = 0
        for g in range(games):
            res = play_game(models[f1], models[f2], temperature=temperature)
            if res == "1-0":
                wins += 1
            elif res == "0.5-0.5":
                wins += 0.5
            results.append((f1, f2, wins))

        pct = wins / games * 100
        print(f"  [{idx+1}/{total}] {f1} vs {f2}: {wins:.0f}/{games} ({pct:.0f}%)")

    ratings = compute_elo(results)
    print("\nElo Ratings:")
    print("-" * 50)
    for name, rating in sorted(ratings.items(), key=lambda x: -x[1]):
        print(f"  {name:<30s}  {rating:7.1f}")

    with open(os.path.join(models_dir, "elo_ratings.json"), "w") as f:
        json.dump({k: round(v, 1) for k, v in ratings.items()}, f, indent=2)
    print("\nRatings saved to models/elo_ratings.json")

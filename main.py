# Main entry point for the chess bot CLI
# Routes commands to train, play, evaluate, or list models

import os
import argparse
import torch
from model import ChessNet
from model_io import save_model, load_model, list_models
from training import train
from elo import elo_eval
from play import play_human


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chess bot")
    sub = parser.add_subparsers(dest="command")

    train_p = sub.add_parser("train", help="Train a new model")
    train_p.add_argument("--games", type=int, default=100)
    train_p.add_argument("--epochs", type=int, default=10)
    train_p.add_argument("--save", type=str, default=None)

    play_p = sub.add_parser("play", help="Play against a saved model")
    play_p.add_argument("model", type=str)
    play_p.add_argument("--color", type=str, default="black")

    eval_p = sub.add_parser("eval", help="Evaluate models with Elo")
    eval_p.add_argument("--games", type=int, default=20)
    eval_p.add_argument("--temp", type=float, default=0.5)

    sub.add_parser("list", help="List saved models")

    args = parser.parse_args()

    if args.command == "train":
        model = ChessNet()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        save_path = args.save
        if save_path and not save_path.endswith(".pt"):
            save_path = os.path.join("models", save_path + ".pt")
        train(
            model,
            optimizer,
            n_games=args.games,
            epochs=args.epochs,
            save_path=save_path,
        )

    elif args.command == "play":
        play_human(args.model, color=args.color)

    elif args.command == "eval":
        elo_eval(games=args.games, temperature=args.temp)

    elif args.command == "list":
        list_models()

    else:
        parser.print_help()

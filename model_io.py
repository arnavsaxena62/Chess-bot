# Model saving, loading, and listing utilities
# Handles persistence of trained model weights to disk

import os
import torch
from datetime import datetime
from model import ChessNet


def save_model(model, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(path):
    model = ChessNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def list_models(models_dir="models"):
    if not os.path.exists(models_dir):
        print("No models directory found.")
        return
    files = [f for f in os.listdir(models_dir) if f.endswith(".pt")]
    if not files:
        print("No saved models found.")
        return
    for f in sorted(files):
        fpath = os.path.join(models_dir, f)
        size = os.path.getsize(fpath)
        mtime = datetime.fromtimestamp(os.path.getmtime(fpath)).strftime(
            "%Y-%m-%d %H:%M"
        )
        print(f"  {f:<30s}  {size // 1024:>6d} KB  {mtime}")

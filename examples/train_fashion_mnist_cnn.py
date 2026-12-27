"""Train a pure-NumPy Project Avalanche CNN on Fashion-MNIST (Checkpoint 4).

Saves:
  - Training curves plot: reports/fashion_mnist_cnn_curves.png
  - Full experiment log:  reports/fashion_mnist_cnn_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

# Non-interactive backend so plotting never blocks in headless terminals/CI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from avalanche import data, losses, models, optim, training


def random_horizontal_flip(
    x_batch: np.ndarray, rng: np.random.Generator, p: float = 0.5
) -> np.ndarray:
    """Randomly flip each ``(C, H, W)`` image left-to-right with probability ``p``."""
    flipped = x_batch.copy()
    mask = rng.random(len(x_batch)) < p
    if np.any(mask):
        flipped[mask] = flipped[mask, :, :, ::-1]
    return flipped


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an Avalanche SimpleCNN on Fashion-MNIST (target: >= 90% test accuracy)."
    )
    parser.add_argument(
        "--conv-channels",
        nargs=2,
        type=int,
        default=[12, 24],
        help="Output channels for the two Conv2D blocks (default: 12 24).",
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=96, help="Hidden Linear layer width."
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial learning rate.")
    parser.add_argument(
        "--optimizer",
        choices=["adam", "sgd"],
        default="adam",
        help="Optimizer choice (default: adam).",
    )
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum (SGD only).")
    parser.add_argument(
        "--weight-decay", type=float, default=1e-4, help="L2 weight decay strength."
    )
    parser.add_argument(
        "--lr-decay-epoch",
        type=int,
        default=7,
        help="Epoch at which to multiply lr by --lr-decay-factor (0 disables).",
    )
    parser.add_argument(
        "--lr-decay-factor",
        type=float,
        default=0.3,
        help="Multiplicative learning-rate decay factor.",
    )
    parser.add_argument(
        "--val-split", type=int, default=5000, help="Validation images held out from train."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-random-hflip",
        action="store_true",
        help="Disable random horizontal flip augmentation on training batches.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="datasets/fashion_mnist",
        help="Local Fashion-MNIST directory.",
    )
    parser.add_argument(
        "--reports-dir", type=str, default="reports", help="Directory for plots & logs."
    )
    return parser.parse_args(argv)


def plot_curves(
    history: dict[str, list[float]],
    test_acc: float,
    output_path: Path,
    title_suffix: str = "",
) -> None:
    """Save a crisp 2-panel loss and accuracy plot for Fashion-MNIST CNN."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax_loss.plot(epochs, history["train_loss"], marker="o", markersize=4, label="Train Loss")
    if history["val_loss"]:
        ax_loss.plot(epochs, history["val_loss"], marker="s", markersize=4, label="Val Loss")
    ax_loss.set_title("Cross-Entropy Loss vs. Epochs")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend()

    train_acc_pct = [v * 100.0 for v in history["train_acc"]]
    ax_acc.plot(epochs, train_acc_pct, marker="o", markersize=4, label="Train Acc")
    if history["val_acc"]:
        val_acc_pct = [v * 100.0 for v in history["val_acc"]]
        ax_acc.plot(epochs, val_acc_pct, marker="s", markersize=4, label="Val Acc")
    ax_acc.axhline(
        test_acc * 100.0,
        color="tab:green",
        linestyle="--",
        linewidth=1.5,
        label=f"Final Test Acc ({test_acc * 100.0:.2f}%)",
    )
    ax_acc.axhline(
        90.0,
        color="tab:red",
        linestyle=":",
        linewidth=1.2,
        label="Target (90.0%)",
    )
    ax_acc.set_title("Accuracy vs. Epochs")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend(loc="lower right")

    fig.suptitle(
        f"Project Avalanche — Fashion-MNIST CNN{title_suffix}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    np.random.seed(args.seed)

    print("=== Project Avalanche: Fashion-MNIST CNN Training (Checkpoint 4) ===", flush=True)
    print(f"Loading Fashion-MNIST from {args.data_dir} ...", flush=True)
    ds = data.load_fashion_mnist(
        data_dir=args.data_dir,
        normalize=True,
        flatten=False,
        add_channel_dim=True,
        val_split=args.val_split,
        seed=args.seed,
        dtype=np.float32,
    )
    print(
        f"Dataset ready: train={ds.x_train.shape}, val={ds.x_val.shape}, "
        f"test={ds.x_test.shape}, mean={ds.mean:.4f}, std={ds.std:.4f}",
        flush=True,
    )

    conv_ch = (int(args.conv_channels[0]), int(args.conv_channels[1]))
    model = models.SimpleCNN(
        in_channels=1,
        conv_channels=conv_ch,
        hidden_dim=args.hidden_dim,
        num_classes=10,
        image_size=28,
        dtype=np.float32,
        rng=np.random.default_rng(args.seed),
    )
    num_params = sum(p.size for p in model.parameters())
    print(f"Model: {model} | total trainable params: {num_params:,}", flush=True)

    criterion = losses.CrossEntropyLoss()
    if args.optimizer == "adam":
        optimizer: optim.Optimizer = optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    use_hflip = not args.no_random_hflip
    augment_fn = random_horizontal_flip if use_hflip else None
    decay_epoch = args.lr_decay_epoch if args.lr_decay_epoch > 0 else None

    history = training.fit(
        model=model,
        x_train=ds.x_train,
        y_train=ds.y_train,
        criterion=criterion,
        optimizer=optimizer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        x_val=ds.x_val if args.val_split > 0 else None,
        y_val=ds.y_val if args.val_split > 0 else None,
        seed=args.seed,
        lr_decay_epoch=decay_epoch,
        lr_decay_factor=args.lr_decay_factor,
        augment_fn=augment_fn,
        verbose=True,
    )

    test_loss, test_acc = training.evaluate(model, ds.x_test, ds.y_test, criterion)
    total_time = float(sum(history["epoch_time_sec"]))
    print(
        f"\nFinal Test Results: test_loss={test_loss:.4f} | "
        f"test_acc={test_acc * 100.0:.2f}% | total_train_time={total_time:.2f}s",
        flush=True,
    )

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_path = reports_dir / "fashion_mnist_cnn_curves.png"
    metrics_path = reports_dir / "fashion_mnist_cnn_metrics.json"

    plot_curves(
        history=history,
        test_acc=test_acc,
        output_path=plot_path,
        title_suffix=f" (conv={conv_ch}, fc={args.hidden_dim}, {args.optimizer.upper()})",
    )

    metrics = {
        "seed": args.seed,
        "architecture": {
            "name": "SimpleCNN",
            "in_channels": 1,
            "conv_channels": list(conv_ch),
            "hidden_dim": args.hidden_dim,
            "num_classes": 10,
            "activation": "ReLU",
            "pooling": "MaxPool2D(2, 2)",
            "loss": "CrossEntropyLoss (Log-Sum-Exp)",
            "num_parameters": int(num_params),
            "dtype": "float32",
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": args.optimizer,
            "initial_lr": args.lr,
            "momentum": args.momentum if args.optimizer == "sgd" else None,
            "weight_decay": args.weight_decay,
            "lr_decay_epoch": decay_epoch,
            "lr_decay_factor": args.lr_decay_factor if decay_epoch is not None else None,
            "random_hflip": use_hflip,
        },
        "dataset_stats": {
            "name": "Fashion-MNIST",
            "train_size": int(len(ds.x_train)),
            "val_size": int(len(ds.x_val)),
            "test_size": int(len(ds.x_test)),
            "mean": ds.mean,
            "std": ds.std,
        },
        "history": history,
        "final_metrics": {
            "train_loss": history["train_loss"][-1],
            "train_acc": history["train_acc"][-1],
            "val_loss": history["val_loss"][-1] if history["val_loss"] else None,
            "val_acc": history["val_acc"][-1] if history["val_acc"] else None,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "total_train_time_sec": total_time,
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved curves plot -> {plot_path}")
    print(f"Saved metrics log -> {metrics_path}")


if __name__ == "__main__":
    main()

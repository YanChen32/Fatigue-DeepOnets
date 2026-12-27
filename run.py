"""Train the fatigue operator or predict a crack history from an initial field."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.dataset import DATA, TRAIN_SIZE, grid, load
from src.predict import predict
from src.train import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run a short CPU example on the included data")
    train = commands.add_parser("train", help="Train the main ensemble on the complete FE data")
    infer = commands.add_parser("predict", help="Predict from one or more saved networks")
    for command in (demo, train, infer):
        command.add_argument("problem", choices=TRAIN_SIZE)
    train.add_argument("--data", type=Path, required=True, help="Directory of paired NPZ and JSON files")
    train.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    train.add_argument("--steps", type=int, help="Adam updates per network")
    infer.add_argument("--models", type=Path, nargs="+", help="Checkpoint files, default seeds 0 to 4")
    infer.add_argument("--input", type=Path, help="NPZ containing coords, alpha0, Umax and R")
    infer.add_argument("--output", type=Path, help="Prediction archive (.npz)")
    for command in (train, infer):
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    problem = args.problem
    example = DATA / problem / "input.npz"
    folder = Path("runs") / problem

    if args.command == "train":
        if len(args.seeds) != len(set(args.seeds)):
            parser.error("Each seed must be distinct")
        training = load(problem, args.data)
        for seed in args.seeds:
            fit(training, folder / f"seed{seed}.pt", seed, args.device, args.steps)
        return

    if args.command == "demo":
        torch.set_num_threads(1)
        folder = Path("runs") / "demo" / problem
        checkpoint = folder / "example.pt"
        fit(load(problem), checkpoint, 0, "cpu", steps=2, batch_points=128)
        # Use a subset of output locations to keep the example fast on a CPU.
        points = grid(problem)[2][::128]
        result = predict(problem, [checkpoint], example, query_coords=points)
        output = folder / "prediction.npz"
    else:
        paths = args.models or [folder / f"seed{k}.pt" for k in range(5)]
        output = args.output or folder / "prediction.npz"
        source = args.input or example
        if output.suffix != ".npz" or output.resolve() == source.resolve():
            parser.error("Choose a separate .npz file for the predictions")
        result = predict(problem, paths, source, device=args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    print(f"Saved {len(result['s'])} stages at {len(result['coords'])} points to {output}")


if __name__ == "__main__":
    main()

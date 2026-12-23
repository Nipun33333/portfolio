import argparse
from pathlib import Path

import joblib
import pandas as pd

from .experiment import fit_experiment, score_batch
from .features import IDS
from .simulate import simulate


def read(path):
    return pd.read_csv(path, dtype={name: str for name in IDS}, keep_default_na=False)


def main():
    parser = argparse.ArgumentParser(description="Payment risk ranking experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="train and evaluate on the reproducible simulator")
    demo.add_argument("--seed", type=int, default=17)
    train = commands.add_parser("train", help="train and evaluate on a labelled CSV")
    train.add_argument("csv")
    for command in (demo, train):
        command.add_argument("--out", type=Path, default=Path("runs/demo"))
        command.add_argument("--budget", type=int, default=20)
        command.add_argument("--label-delay", type=int, default=3)
    score = commands.add_parser("score", help="create a ranked end-of-day queue")
    for name in ("model", "history", "incoming", "output"):
        score.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "score":
        result = score_batch(joblib.load(args.model), read(args.history), read(args.incoming))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"Wrote {len(result)} scores and {int(result.review.sum())} review flags.")
        return
    if args.command == "demo":
        data = simulate(seed=args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        final_day = data.timestamp.dt.floor("D") == data.timestamp.max().floor("D")
        data.loc[~final_day].drop(columns="fraud").to_csv(args.out / "history.csv", index=False)
        data.loc[final_day].drop(columns="fraud").to_csv(args.out / "incoming.csv", index=False)
    else:
        data = read(args.csv)
    report = fit_experiment(data, args.out, args.budget, args.label_delay)
    winner = report["selected_model"]
    test = report["test"][winner]
    print(f"{winner}: caught {test['caught']}/{test['frauds']} frauds in {test['reviews']} reviews.")


if __name__ == "__main__":
    main()

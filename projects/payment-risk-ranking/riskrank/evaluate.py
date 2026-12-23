"""Chronological splits and day-level review policy evaluation."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def periods(times, label_delay):
    if label_delay < 0:
        raise ValueError("label delay cannot be negative")
    day = times.dt.floor("D")
    start, end = day.min(), day.max() + pd.Timedelta(days=1)
    span = (end - start).days
    val = start + pd.Timedelta(days=int(span * 0.55))
    test = start + pd.Timedelta(days=int(span * 0.78))
    gap = pd.Timedelta(days=label_delay)
    return {"train": day < val - gap,
            "validation": (day >= val) & (day < test - gap),
            "test": day >= test}


def rank_daily(frame, budget):
    if budget < 1:
        raise ValueError("daily budget must be positive")
    ranked = frame.assign(day=frame.timestamp.dt.floor("D")).sort_values(
        ["day", "score", "event_id"], ascending=[True, False, True])
    ranked["rank"] = ranked.groupby("day").cumcount() + 1
    ranked["review"] = ranked["rank"] <= budget
    return ranked


def daily_counts(ranked):
    return ranked.assign(caught=ranked.fraud * ranked.review).groupby("day").agg(
        payments=("fraud", "size"), frauds=("fraud", "sum"),
        reviews=("review", "sum"), caught=("caught", "sum"))


def metrics(ranked):
    daily = daily_counts(ranked)
    caught = int(daily.caught.sum())
    reviews = int(daily.reviews.sum())
    frauds = int(daily.frauds.sum())
    return {"average_precision": float(average_precision_score(ranked.fraud, ranked.score)),
            "precision_at_budget": caught / reviews, "recall_at_budget": caught / frauds,
            "caught": caught, "reviews": reviews, "frauds": frauds,
            "payments": len(ranked)}


def paired_interval(chosen, baseline, seed=701, repetitions=2000):
    a, b = daily_counts(chosen), daily_counts(baseline)
    draws = np.random.default_rng(seed).integers(len(a), size=(repetitions, len(a)))
    gains = (a.caught - b.caught).to_numpy()[draws].sum(axis=1)
    totals = a.frauds.to_numpy()[draws].sum(axis=1)
    return np.quantile(gains[totals > 0] / totals[totals > 0], [0.025, 0.975]).tolist()

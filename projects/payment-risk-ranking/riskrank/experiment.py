"""Train on past labels, select on validation, evaluate once on the final period."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .evaluate import daily_counts, metrics, paired_interval, periods, rank_daily
from .features import FEATURES, RAW, build_features, ordered_events


def fit_experiment(frame, out, budget=20, delay=3):
    data = ordered_events(frame).set_index("event_id", drop=False)
    if "fraud" not in frame or not frame.fraud.isin([0, 1]).all():
        raise ValueError("expected fraud labels coded 0 or 1")
    labels = pd.Series(frame.fraud.to_numpy(), index=frame.event_id.astype(str))
    data["fraud"] = labels.reindex(data.index).astype(int)
    masks = periods(data.timestamp, delay)
    for name, mask in masks.items():
        if data.loc[mask, "fraud"].nunique() != 2:
            raise ValueError(f"{name} needs both classes; supply a longer labelled history")
    x = build_features(frame)
    train = masks["train"]
    candidates = {
        "logistic_history": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)), FEATURES),
        "boosted_raw": (HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=15,
                          learning_rate=0.08, early_stopping=False, random_state=17), RAW),
        "boosted_history": (HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=15,
                              learning_rate=0.08, early_stopping=False, random_state=17), FEATURES),
    }
    tables = {"validation": {}, "test": {}}
    with threadpool_limits(limits=2):
        for model, cols in candidates.values():
            model.fit(x.loc[train, cols], data.loc[train, "fraud"])
        for split in ("validation", "test"):
            mask = masks[split]
            base = data.loc[mask, ["event_id", "timestamp", "amount", "fraud"]].reset_index(drop=True)
            tables[split]["amount_only"] = rank_daily(base.assign(score=base.amount), budget)
            for name, (model, cols) in candidates.items():
                scores = model.predict_proba(x.loc[mask, cols])[:, 1]
                tables[split][name] = rank_daily(base.assign(score=scores), budget)
            if split == "validation":
                # Fixed tie-breakers: average precision, then candidate order.
                winner = max(candidates, key=lambda n: (metrics(tables[split][n])["caught"],
                             metrics(tables[split][n])["average_precision"]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    holdout = tables["test"][winner]
    report = {
        "budget_per_day": budget, "label_delay_days": delay, "selected_model": winner,
        "selection_rule": "validation caught at daily budget, then validation average precision",
        "periods": {s: {"first": data.loc[m, "timestamp"].min().isoformat(),
                        "last": data.loc[m, "timestamp"].max().isoformat(),
                        "rows": int(m.sum())} for s, m in masks.items()},
        "excluded_label_rows": int(len(data) - sum(m.sum() for m in masks.values())),
        "validation": {k: metrics(v) for k, v in tables["validation"].items()},
        "test": {k: metrics(v) for k, v in tables["test"].items()},
        "test_recall_gain_over_amount_95pct_day_bootstrap": paired_interval(
            holdout, tables["test"]["amount_only"]),
        "budget_sensitivity": {str(b): metrics(rank_daily(holdout, b))
                               for b in sorted({max(1, budget // 2), budget, budget * 2})},
    }
    context = x.loc[holdout.event_id].set_axis(holdout.index)
    segments = {"fewer_than_5_prior_payments": context.prior_count < np.log1p(5),
                "at_least_5_prior_payments": context.prior_count >= np.log1p(5),
                "previously_seen_device": context.known_device == 1,
                "new_device_for_account": context.known_device == 0}
    slices = []
    for segment, mask in segments.items():
        subset = holdout.loc[mask]
        caught = int((subset.fraud * subset.review).sum())
        frauds, reviews = int(subset.fraud.sum()), int(subset.review.sum())
        slices.append({"segment": segment, "payments": len(subset), "frauds": frauds,
                       "reviews": reviews, "caught": caught,
                       "recall": caught / frauds if frauds else None,
                       "precision": caught / reviews if reviews else None})
    pd.DataFrame(slices).to_csv(out / "test_segments.csv", index=False)
    daily_counts(holdout).to_csv(out / "daily_test.csv")
    model, cols = candidates[winner]
    joblib.dump({"model": model, "columns": cols, "budget": budget,
                 "eligible_from": data.loc[masks["test"], "timestamp"].min().floor("D")},
                out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def score_batch(bundle, history, incoming):
    new = ordered_events(incoming)
    if new.empty:
        raise ValueError("supply at least one incoming payment")
    if new.timestamp.min() < bundle["eligible_from"]:
        raise ValueError("incoming events predate model selection")
    old = ordered_events(history)
    if len(old) and old.timestamp.max() >= new.timestamp.min():
        raise ValueError("history must end strictly before the incoming batch")
    x = build_features(pd.concat([old, new], ignore_index=True)).loc[new.event_id, bundle["columns"]]
    with threadpool_limits(limits=2):
        new["score"] = bundle["model"].predict_proba(x)[:, 1]
    return rank_daily(new[["event_id", "timestamp", "score"]], bundle["budget"])

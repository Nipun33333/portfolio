"""A synthetic event stream with recurring customers and changing fraud behaviour."""
import numpy as np
import pandas as pd


def simulate(days=90, per_day=1200, seed=17):
    if days < 1 or per_day < 1:
        raise ValueError("days and per_day must be positive")
    rng = np.random.default_rng(seed)
    people, shops = 2000, 160
    spend = rng.lognormal(3.65, 0.7, people)
    home = rng.integers(0, 12, people)
    favorites = rng.integers(0, shops, (people, 5))
    popularity = rng.lognormal(0, 0.95, people)
    popularity /= popularity.sum()
    n = days * per_day
    account = rng.choice(people, n, p=popularity)
    day = np.repeat(np.arange(days), per_day)
    when = day * 86400 + rng.integers(86400, size=n)
    # Latent scenarios drive observations. Their identities never enter the model.
    fraud = rng.random(n) < (0.012 + 0.006 * (day >= days * 0.68))
    probing = fraud & (rng.random(n) < np.where(day < days * 0.68, 0.25, 0.57))
    takeover = fraud & ~probing
    travel = rng.random(n) < 0.065
    alternate_device = rng.random(n) < (0.06 + 0.36 * fraud + 0.12 * travel)
    new_shop = rng.random(n) < (0.24 + 0.38 * fraud)
    merchant = np.where(new_shop, rng.integers(shops, size=n),
                        favorites[account, rng.integers(5, size=n)])
    # Alternate devices can recur for both genuine users and fraudsters.
    device = account + np.where(alternate_device, people * rng.integers(1, 5, n), 0)
    shared = rng.random(n) < (0.025 + 0.25 * probing)
    device[shared] = 5 * people + rng.integers(0, 100, shared.sum())
    foreign = travel | (rng.random(n) < 0.34 * takeover)
    region = (home[account] + foreign * rng.integers(1, 12, size=n)) % 12
    amount = spend[account] * rng.lognormal(0, 0.72, n)
    amount *= np.where(takeover, 2.8, np.where(probing, 0.16, 1.0))
    return pd.DataFrame({
        "event_id": [f"tx{i:08d}" for i in range(n)],
        "timestamp": pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(when, unit="s"),
        "account": account.astype(str), "device": device.astype(str),
        "merchant": merchant.astype(str), "region": region.astype(str),
        "amount": np.maximum(amount.round(2), 0.01), "fraud": fraud.astype(int),
    }).sort_values(["timestamp", "event_id"]).reset_index(drop=True)

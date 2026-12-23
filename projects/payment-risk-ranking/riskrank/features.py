"""Point-in-time features; labels are deliberately absent from this module."""
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

IDS = ["event_id", "account", "device", "merchant", "region"]
RAW = ["log_amount", "hour_sin", "hour_cos", "weekday"]
BEHAVIOR = ["prior_count", "amount_vs_history", "recent_payments_1h",
            "hours_since_last", "known_device", "known_merchant", "known_region",
            "prior_accounts_per_device"]
FEATURES = RAW + BEHAVIOR


def ordered_events(frame):
    columns = IDS + ["timestamp", "amount"]
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    data = frame[columns].copy()
    for name in IDS:
        if data[name].isna().any() or data[name].astype(str).str.strip().eq("").any():
            raise ValueError(f"empty {name}")
        data[name] = data[name].astype(str)
    if data.event_id.duplicated().any():
        raise ValueError("duplicate event_id")
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True, errors="raise", format="mixed")
    data["amount"] = pd.to_numeric(data.amount, errors="raise")
    if data.timestamp.isna().any() or not np.isfinite(data.amount).all() or (data.amount <= 0).any():
        raise ValueError("timestamps must exist and amounts must be finite and positive")
    return data.sort_values(["timestamp", "event_id"]).reset_index(drop=True)


def build_features(frame):
    data = ordered_events(frame)
    counts, sums, last = Counter(), Counter(), {}
    recent = defaultdict(deque)
    devices, merchants, regions, users = (defaultdict(set) for _ in range(4))
    output = []
    # Defer state updates across timestamp ties so simultaneous events cannot
    # reveal one another, even if their event IDs happen to be sortable.
    pending = []
    active = None

    def update():
        for a, d, m, r, amount in pending:
            counts[a] += 1
            sums[a] += amount
            last[a] = active
            recent[a].append(active)
            devices[a].add(d)
            merchants[a].add(m)
            regions[a].add(r)
            users[d].add(a)
        pending.clear()

    for row in data.itertuples(index=False):
        now = row.timestamp.value // 10**9
        if active != row.timestamp.value:
            update()
            active = row.timestamp.value
        a = row.account
        times = recent[a]
        while times and times[0] < active - 3600 * 10**9:
            times.popleft()
        count = counts[a]
        typical = sums[a] / count if count else row.amount
        angle = 2 * np.pi * (now % 86400) / 86400
        output.append((np.log1p(row.amount), np.sin(angle), np.cos(angle), row.timestamp.weekday(),
                       np.log1p(count), np.log(row.amount / typical), len(times),
                       (active - last[a]) / 3.6e12 if count else -1,
                       int(row.device in devices[a]), int(row.merchant in merchants[a]),
                       int(row.region in regions[a]), np.log1p(len(users[row.device]))))
        pending.append((a, row.device, row.merchant, row.region, row.amount))
    return pd.DataFrame(output, columns=FEATURES, index=data.event_id)

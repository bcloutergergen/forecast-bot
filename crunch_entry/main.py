"""Entry for CrunchDAO's weekly stock-ranking contest (DataCrunch Equity Market Neutral #2).

Ridge regression on the given features plus fixed random nonlinear features. Every week counts alike.
The penalty is fixed: a walk-forward check on the contest's data (260 weeks, refit every 26) found
no gain from weighting recent weeks more or from other penalties. A held-out year is still scored
and printed as a health check. Only running sums are kept, so memory stays small however long the
history is. Deterministic; needs numpy and pandas only.
"""
import os

import numpy as np
import pandas as pd

HALF_LIFE = 0            # weeks after which an observation counts half; 0 = every week counts alike
HOLDOUT = 52             # latest weeks scored as a health check
N_RANDOM = 600           # random nonlinear features
PENALTIES = (1.0,)
SEED = 7


def feature_columns(frame):
    return [c for c in frame.columns if c.startswith("Feature_")]


def projection(n_features):
    rng = np.random.default_rng(SEED)
    weights = rng.standard_normal((n_features, N_RANDOM)).astype(np.float32) / np.sqrt(n_features)
    return weights, (rng.uniform(-1, 1, N_RANDOM)).astype(np.float32)


def design(raw, weights, shift):
    """One week's inputs: features standardised within the week, then the random nonlinear ones."""
    x = np.nan_to_num(raw.astype(np.float32), nan=np.nan, posinf=np.nan, neginf=np.nan)
    mean = np.nan_to_num(np.nanmean(x, axis=0)) if len(x) else 0.0
    x = np.nan_to_num(x - mean)
    sd = x.std(axis=0)
    x = np.clip(x / np.where(sd > 1e-9, sd, 1.0), -5, 5)
    z = np.maximum(x @ weights + shift, 0)
    z -= z.mean(axis=0)
    zsd = z.std(axis=0)
    return np.hstack([x, z / np.where(zsd > 1e-9, zsd, 1.0)])


def standard_target(y):
    """Within-week target, centred, extremes pulled in, unit variance."""
    y = np.nan_to_num(y.astype(np.float64))
    y = y - y.mean()
    sd = y.std()
    y = np.clip(y / sd, -4, 4) if sd > 1e-12 else y
    return (y - y.mean()).astype(np.float32)


def solve(gram, cross, penalty):
    d = len(gram)
    return np.linalg.solve(gram + penalty * (np.trace(gram) / d) * np.eye(d), cross)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else 0.0


def train(X_train, y_train, model_directory_path, loop_moon, embargo):
    cols = feature_columns(X_train)
    weights, shift = projection(len(cols))
    target = y_train.set_index(["moon", "id"])["target"]
    moons = np.sort(y_train["moon"].unique())
    moons = moons[moons <= loop_moon - embargo] if (moons <= loop_moon - embargo).any() else moons
    split = moons[-HOLDOUT] if len(moons) > 3 * HOLDOUT else moons[max(1, int(len(moons) * 0.8))]
    d = len(cols) + N_RANDOM
    gram, cross = np.zeros((d, d)), np.zeros(d)
    gram_late, cross_late, held = np.zeros((d, d)), np.zeros(d), []
    rows_by_moon = X_train.groupby("moon", sort=True).indices
    for moon in moons:
        if moon not in rows_by_moon:
            continue
        part = X_train.iloc[rows_by_moon[moon]]
        y = target.reindex(pd.MultiIndex.from_arrays([part["moon"], part["id"]])).to_numpy()
        known = np.isfinite(y)
        if known.sum() < 20:
            continue
        x = design(part[cols].to_numpy(), weights, shift)[known]
        y = standard_target(y[known])
        w = (0.5 ** ((moons[-1] - moon) / HALF_LIFE) if HALF_LIFE else 1.0) / len(y)
        if moon < split:
            if moon < split - embargo:                             # keep the choice of penalty honest
                gram += w * (x.T @ x)
                cross += w * (x.T @ y)
            else:
                gram_late += w * (x.T @ x)
                cross_late += w * (x.T @ y)
        else:
            gram_late += w * (x.T @ x)
            cross_late += w * (x.T @ y)
            held.append((x, y))
    scores = []
    for penalty in PENALTIES:
        beta = solve(gram, cross, penalty)
        scores.append(float(np.mean([corr(x @ beta, y) for x, y in held])) if held else 0.0)
    best = PENALTIES[int(np.argmax(scores))]
    beta = solve(gram + gram_late, cross + cross_late, best)
    os.makedirs(model_directory_path, exist_ok=True)
    np.savez(os.path.join(model_directory_path, "model.npz"), beta=beta.astype(np.float32),
             columns=np.array(cols), penalty=best, scores=np.array(scores))
    print(f"penalty {best}, held-out weekly correlation {max(scores):.4f}")


def infer(X_test, model_directory_path, loop_moon, embargo):
    saved = np.load(os.path.join(model_directory_path, "model.npz"))
    cols = [str(c) for c in saved["columns"]]
    weights, shift = projection(len(cols))
    out = X_test[["moon", "id"]].copy()
    out["prediction"] = 0.0
    for _, rows in X_test.groupby("moon", sort=True).indices.items():
        p = design(X_test.iloc[rows][cols].to_numpy(), weights, shift) @ saved["beta"]
        p = p - p.mean()
        top = np.abs(p).max()
        out.iloc[rows, out.columns.get_loc("prediction")] = p / top if top > 0 else p   # must lie in [-1, 1]
    return out

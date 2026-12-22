"""Walk-forward check of the entry on the contest's real data.

Usage: python evaluate.py <data directory> <path to main.py>

Every setting is judged only on weeks it never saw: the model is refitted every REFIT weeks from
weeks at least five behind the one being predicted, exactly what the contest's runner hands over.
Prints weekly correlation statistics per setting, then runs train() and infer() from main.py on a
slice of the data to check the interface.
"""
import collections
import importlib.util
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TEST_WEEKS = 260
REFIT = 26
GAP = 5                      # the runner gives weeks strictly before (week - 4)
HALF_LIVES = (130, 260, 0)   # 0 = no decay
PENALTIES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def load_entry(path):
    spec = importlib.util.spec_from_file_location("entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(directory):
    file = pq.ParquetFile(os.path.join(directory, "X.reduced.parquet"))
    cols = [c for c in file.schema_arrow.names if c.startswith("Feature_")]
    keys = file.read(columns=["id", "moon"]).to_pandas()
    x = np.empty((len(keys), len(cols)), dtype=np.float32)
    for start in range(0, len(cols), 115):
        chunk = cols[start:start + 115]
        table = file.read(columns=chunk)
        for j, name in enumerate(chunk):
            x[:, start + j] = table.column(name).to_numpy(zero_copy_only=False)
        del table
    y = pd.read_parquet(os.path.join(directory, "y.reduced.parquet"))
    target = keys.merge(y, on=["moon", "id"], how="left")["target"].to_numpy()
    return keys, cols, x, target


def main(directory, entry_path):
    entry = load_entry(entry_path)
    started = time.time()
    with open(os.path.join(directory, "moons_split.json")) as fd:
        for name, moons in json.load(fd).items():
            print(f"split {name}: {len(moons)} weeks, {moons[:2]} .. {moons[-2:]}")
    keys, cols, x_all, target = load(directory)
    moon = keys["moon"].to_numpy()
    print(f"loaded {x_all.shape} in {time.time() - started:.0f}s; missing feature share "
          f"{float(np.isnan(x_all[::50]).mean()):.4f}; missing target share {float(np.isnan(target).mean()):.4f}")
    order = np.argsort(moon, kind="stable")
    moons, starts = np.unique(moon[order], return_index=True)
    ends = list(starts[1:]) + [len(order)]
    rows = {int(m): order[s:e] for m, s, e in zip(moons, starts, ends)}

    n_lin = len(cols)
    weights, shift = entry.projection(n_lin)
    d = n_lin + entry.N_RANDOM
    variants = {"linear": n_lin, "linear+random": d}
    gram = {h: np.zeros((d, d)) for h in HALF_LIVES}
    cross = {h: np.zeros(d) for h in HALF_LIVES}
    waiting = collections.deque()
    betas = {}
    scores = collections.defaultdict(list)
    test_weeks = min(TEST_WEEKS, len(moons) // 3)
    first_test = int(moons[-test_weeks])
    since_fit = REFIT

    for m in moons:
        m = int(m)
        idx = rows[m]
        y = target[idx]
        known = np.isfinite(y)
        if known.sum() < 20:
            continue
        design = entry.design(x_all[idx], weights, shift)[known].astype(np.float64)
        y_std = entry.standard_target(y[known]).astype(np.float64)
        if m >= first_test:
            if since_fit >= REFIT:
                betas = {}
                for h in HALF_LIVES:
                    for name, size in variants.items():
                        for penalty in PENALTIES:
                            betas[(name, h, penalty)] = entry.solve(gram[h][:size, :size], cross[h][:size], penalty)
                since_fit = 0
                print(f"refit at week {m} after {time.time() - started:.0f}s", flush=True)
            since_fit += 1
            y_raw = np.nan_to_num(y[known].astype(np.float64))
            for key, beta in betas.items():
                scores[key].append(entry.corr(design[:, :len(beta)] @ beta, y_raw))
        waiting.append((m, design.T @ design / len(y_std), design.T @ y_std / len(y_std)))
        while waiting and waiting[0][0] <= m + 1 - GAP:      # usable when predicting week m + 1
            _, g, c = waiting.popleft()
            for h in HALF_LIVES:
                if h:
                    gram[h] *= 0.5 ** (1.0 / h)
                    cross[h] *= 0.5 ** (1.0 / h)
                gram[h] += g
                cross[h] += c

    print(f"\nweeks tested: {len(next(iter(scores.values())))} (from week {first_test}); refit every {REFIT}")
    print(f"{'setting':<16}{'half-life':>10}{'penalty':>9}{'mean':>9}{'sd':>8}{'mean/sd':>9}{'share>0':>9}{'last 52':>9}")
    table = []
    for (name, h, penalty), values in scores.items():
        v = np.array(values)
        table.append((v.mean(), name, h, penalty, v.std(), (v > 0).mean(), v[-52:].mean()))
    for mean, name, h, penalty, sd, positive, late in sorted(table, reverse=True):
        print(f"{name:<16}{h:>10}{penalty:>9}{mean:>9.4f}{sd:>8.4f}{mean / sd:>9.3f}{positive:>9.2f}{late:>9.4f}")

    # interface check on the latest 200 weeks: train on all but the last weeks, predict the last one, twice
    last = int(moons[-1])
    keep = np.concatenate([rows[int(m)] for m in moons[-200:]])
    frame = pd.DataFrame(x_all[keep], columns=cols)
    frame.insert(0, "moon", moon[keep])
    frame.insert(0, "id", keys["id"].to_numpy()[keep])
    del x_all
    truth = pd.DataFrame({"id": frame["id"], "moon": frame["moon"], "target": target[keep].astype(np.float32)})
    is_train = (frame["moon"] < last - 4).to_numpy()
    x_test = frame[frame["moon"] == last].reset_index(drop=True)
    outputs = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as model_directory:
            entry.train(frame[is_train].reset_index(drop=True), truth[is_train].reset_index(drop=True), model_directory, last, 4)
            outputs.append(entry.infer(x_test, model_directory, last, 4))
    out = outputs[0]
    assert set(out.columns) == {"id", "moon", "prediction"}, out.columns
    assert np.issubdtype(out["id"].dtype, np.integer) and np.issubdtype(out["moon"].dtype, np.integer)
    assert np.issubdtype(out["prediction"].dtype, np.floating)
    assert np.isfinite(out["prediction"]).all() and out["prediction"].abs().max() <= 1.0
    assert len(out) == len(x_test) and (out["id"].to_numpy() == x_test["id"].to_numpy()).all()
    assert np.array_equal(outputs[0]["prediction"].to_numpy(), outputs[1]["prediction"].to_numpy()), "not deterministic"
    y_last = truth[truth["moon"] == last]["target"].to_numpy()
    print(f"\ninterface check passed: {len(out)} predictions for week {last}, same twice; "
          f"correlation with that week's target {entry.corr(out['prediction'].to_numpy(), np.nan_to_num(y_last.astype(np.float64))):.4f}")
    print(f"total time {time.time() - started:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

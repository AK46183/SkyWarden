"""Step 10b: deep learning model (LSTM): ONE model for all six metrics, 24h-ahead.
Input: last 24 hours of 11 features. Output: for each metric, the change vs the value 24h ago
(same "delta" idea that fixed the temperature trend problem). Same 70/15/15 time split."""
import os
import random

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = "data/features_multan.csv"
METRICS = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]
FEATURES = ["aqi", "pm25", "temp_c", "humidity", "precip_mm", "uv_index", "wind_speed",
            "hour_sin", "hour_cos", "wind_dir_sin", "wind_dir_cos"]
WINDOW = 24
SEED = 42


def scores(y, p):
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p))}


def make_data():
    df = pd.read_csv(DATA, parse_dates=["time"]).sort_values("time")
    tcols = [c for c in df.columns if c.startswith("target_")]
    df = df.dropna(subset=tcols).reset_index(drop=True)
    n = len(df)
    i_val, i_test = int(n * 0.70), int(n * 0.85)

    feats = df[FEATURES].values.astype(np.float32)
    lag = df[[f"{m}_lag24" for m in METRICS]].values.astype(np.float32)
    tgt = df[[f"target_{m}" for m in METRICS]].values.astype(np.float32)
    delta = tgt - lag

    # windows ending at each origin t (needs WINDOW rows of history)
    origins = np.arange(WINDOW - 1, n)
    X = np.stack([feats[t - WINDOW + 1: t + 1] for t in origins])
    split = {
        "train": origins < i_val,
        "val": (origins >= i_val) & (origins < i_test),
        "test": origins >= i_test,
    }
    # scale with train statistics only
    tr = split["train"]
    x_mean, x_std = X[tr].mean(axis=(0, 1)), X[tr].std(axis=(0, 1)) + 1e-6
    d_mean, d_std = delta[origins][tr].mean(axis=0), delta[origins][tr].std(axis=0) + 1e-6
    Xs = (X - x_mean) / x_std
    Ys = (delta[origins] - d_mean) / d_std
    return dict(X=Xs.astype(np.float32), Y=Ys.astype(np.float32), split=split,
                lag=lag[origins], tgt=tgt[origins], d_mean=d_mean, d_std=d_std)


def main():
    import torch
    import torch.nn as nn

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    d = make_data()
    sp = d["split"]
    print("windows:", {k: int(v.sum()) for k, v in sp.items()}, "| features:", len(FEATURES))

    def T(a): return torch.tensor(a)
    Xtr, Ytr = T(d["X"][sp["train"]]), T(d["Y"][sp["train"]])
    Xva, Yva = T(d["X"][sp["val"]]), T(d["Y"][sp["val"]])

    class LSTMNet(nn.Module):
        def __init__(self, n_in, n_out, hidden=64):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.head = nn.Linear(hidden, n_out)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1]))

    model = LSTMNet(len(FEATURES), len(METRICS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best, best_state, bad, patience = 1e9, None, 0, 8

    for epoch in range(1, 81):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xva), Yva).item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        if epoch % 5 == 0 or bad == 0:
            print(f"epoch {epoch:2d} | val loss {v:.4f} | best {best:.4f}")
        if bad >= patience:
            print(f"early stop at epoch {epoch}")
            break
    model.load_state_dict(best_state)
    model.eval()

    os.makedirs("models", exist_ok=True)
    torch.save(best_state, "models/lstm_multan.pt")

    rows = []
    for split_name in ["val", "test"]:
        m_ = sp[split_name]
        with torch.no_grad():
            pred_s = model(T(d["X"][m_])).numpy()
        pred = d["lag"][m_] + pred_s * d["d_std"] + d["d_mean"]
        for j, name in enumerate(METRICS):
            p = pred[:, j]
            if name in ("precip_mm", "uv_index", "wind_speed"):
                p = np.clip(p, 0, None)
            y = d["tgt"][m_][:, j]
            rows.append({"metric": name, "model": "lstm", "split": split_name, **scores(y, p)})
            rows.append({"metric": name, "model": "naive_24h_same_rows", "split": split_name,
                         **scores(y, d["lag"][m_][:, j])})
    res = pd.DataFrame(rows)
    os.makedirs("reports", exist_ok=True)
    res.to_csv("reports/metrics_lstm.csv", index=False)
    pd.set_option("display.width", 120)
    te = res[res.split == "test"]
    print("\nTEST RMSE:\n", te.pivot(index="metric", columns="model", values="RMSE").round(3))
    print("\nTEST R2:\n", te.pivot(index="metric", columns="model", values="R2").round(3))


if __name__ == "__main__":
    main()

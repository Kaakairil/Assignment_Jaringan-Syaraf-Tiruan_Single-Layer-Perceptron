# Single Layer Perceptron — Telecom & Sim Card Plans Dataset
# Ketentuan: split 70/30, seed, stratified; TANPA hidden layer.
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET = "is_churn_risk"
CSV = "data/sim_telecom_plans.csv.gz"

ID_COLS = ["customer_id", "first_name", "last_name", "pincode"]
NUM_COLS = [
    "age", "plan_price_inr", "validity_days", "daily_data_limit_gb",
    "customer_tenure_months", "days_since_recharge",
]
CAT_COLS = ["gender", "telecom_operator", "sim_type", "network_generation", "recharge_mode"]


def load_data():
    df = pd.read_csv(CSV)
    df["last_recharge_date"] = pd.to_datetime(df["last_recharge_date"])
    df["days_since_recharge"] = (pd.Timestamp("2026-11-23") - df["last_recharge_date"]).dt.days
    df = df.drop(columns=ID_COLS + ["last_recharge_date", "city", "state", "active_plan_name"])
    df = pd.get_dummies(df, columns=CAT_COLS, dtype=int)  # one-hot encoding kategorikal
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def split(X, y):
    # 70% latih / 30% uji, seed, stratified — sesuai ketentuan lomba
    return train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)


def feature_sets(X):
    """Kandidat set fitur untuk eksperimen (kolom hasil encode)."""
    num = NUM_COLS
    cat = [c for c in X.columns if c not in NUM_COLS]
    return {
        "age": ["age"],
        "plan_price_inr": ["plan_price_inr"],
        "customer_tenure_months": ["customer_tenure_months"],
        "2 num (age+price)": ["age", "plan_price_inr"],
        "3 num": ["age", "plan_price_inr", "customer_tenure_months"],
        "6 num": NUM_COLS,
        "6 num + 1 cat (sim_type)": NUM_COLS + [c for c in cat if c.startswith("sim_type")],
        "6 num + 2 cat (sim_type+operator)": NUM_COLS + [c for c in cat if c.startswith(("sim_type", "telecom_operator"))],
        "all (6 num + all cat)": list(X.columns),
    }


class SingleLayerPerceptron:
    """Perceptron satu layer (Rosenblatt): update per-sampel, tanpa hidden layer."""

    def __init__(self, lr=0.01, epochs=10, seed=42, activation="step"):
        self.lr, self.epochs, self.seed, self.activation = lr, epochs, seed, activation

    def _act(self, z):
        if self.activation == "step":
            return np.where(z >= 0, 1, 0)
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        raise ValueError("activation tidak dikenal")

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)          # seed untuk bobot awal acak
        self.w_ = rng.uniform(-0.5, 0.5, X.shape[1])
        self.b_ = rng.uniform(-0.5, 0.5)
        for _ in range(self.epochs):
            order = rng.permutation(len(X))             # shuffle tiap epoch
            for i in order:
                z = X[i] @ self.w_ + self.b_
                error = y[i] - self._act(z)
                if error != 0:                          # update hanya saat salah
                    self.w_ += self.lr * error * X[i]
                    self.b_ += self.lr * error
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return (self._act(X @ self.w_ + self.b_) >= 0.5).astype(int)


def run(Xtr, Xte, ytr, yte, name, lr, epochs, activation, seed, member=""):
    t0 = time.time()
    model = SingleLayerPerceptron(lr=lr, epochs=epochs, seed=seed, activation=activation)
    model.fit(Xtr, ytr)
    acc_tr = (model.predict(Xtr) == ytr).mean()
    acc_te = (model.predict(Xte) == yte).mean()
    return {
        "exp_id": name, "lr": lr, "epochs": epochs, "activation": activation,
        "seed_bobot": seed, "n_fitur": Xtr.shape[1],
        "akurasi_latih": round(acc_tr * 100, 2), "akurasi_uji": round(acc_te * 100, 2),
        "detik": round(time.time() - t0, 1), "anggota": member,
    }


def main():
    X, y = load_data()
    Xtr, Xte, ytr, yte = split(X, y)
    print(f"Data latih: {len(Xtr):,} | Data uji: {len(Xte):,}")
    print(f"Distribusi target latih: {np.bincount(ytr)} | uji: {np.bincount(yte)}")
    print(f"Mayoritas (selalu bukan churn): {max(yte.mean(), 1 - yte.mean()) * 100:.2f}% (uji)")

    results = []

    # E0: baseline — semua fitur, scaling, step, lr 0.01
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    results.append(run(Xtr_s, Xte_s, ytr, yte, "E0 baseline all-fitur scaled", 0.01, 10, "step", SEED))

    # E1: pengaruh learning rate
    for lr in [0.001, 0.01, 0.1]:
        results.append(run(Xtr_s, Xte_s, ytr, yte, f"E1 lr={lr}", lr, 10, "step", SEED))

    # E2: pengaruh activation function
    for act in ["step", "sigmoid"]:
        results.append(run(Xtr_s, Xte_s, ytr, yte, f"E2 act={act}", 0.01, 10, act, SEED))

    # E3: pengaruh jumlah fitur (1 -> 2 -> 3 -> semua), scaled
    for name, cols in feature_sets(X).items():
        sc = StandardScaler().fit(Xtr[cols])
        results.append(run(sc.transform(Xtr[cols]), sc.transform(Xte[cols]), ytr, yte,
                           f"E3 fitur: {name}", 0.01, 10, "step", SEED))

    # E4: pengaruh seed bobot awal (stabilitas)
    for seed in [0, 1, 7, 42, 123]:
        results.append(run(Xtr_s, Xte_s, ytr, yte, f"E4 seed={seed}", 0.01, 10, "step", seed))

    # E5: pengaruh jumlah epoch
    for ep in [1, 5, 10, 20]:
        results.append(run(Xtr_s, Xte_s, ytr, yte, f"E5 epochs={ep}", 0.01, ep, "step", SEED))

    # E6: dengan vs tanpa scaling (encoding tetap, karena kategorikal)
    results.append(run(Xtr.values, Xte.values, ytr, yte, "E6 tanpa scaling", 0.01, 10, "step", SEED))

    out = pd.DataFrame(results)
    out.to_csv("results/hasil_eksperimen.csv", index=False)
    print("\n" + out.to_string(index=False))
    best = out.loc[out["akurasi_uji"].idxmax()]
    print(f"\nTERBAIK: {best['exp_id']} — latih {best['akurasi_latih']}% | uji {best['akurasi_uji']}%")


if __name__ == "__main__":
    main()

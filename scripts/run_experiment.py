import os
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import joblib

from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

SEED = 42
TRAIN_SIZE = 150_000
TEST_SIZE = 60_000
N_JOBS = min(4, os.cpu_count() or 1)

ROOT = Path(os.environ["DATASET"])
OUT = Path("results")
FIG = Path("figures")

OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

rng = np.random.default_rng(SEED)

inventory = pd.read_csv(
    OUT / "file_inventory.csv"
)

# ----------------------------------------
# 1. File-level split
# ----------------------------------------

train_files = []
test_files = []

for category, group in inventory.groupby(
    "category", sort=True
):
    ids = rng.permutation(group.index.to_numpy())

    if len(ids) == 1:
        # Singleton attack categories:
        # held out for unseen-attack evaluation.
        test_files.extend(ids)
    else:
        n_test = max(1, round(len(ids) * 0.25))
        n_test = min(n_test, len(ids) - 1)

        test_files.extend(ids[:n_test])
        train_files.extend(ids[n_test:])

train_inv = inventory.loc[train_files].copy()
test_inv = inventory.loc[test_files].copy()

assert set(train_inv["file"]).isdisjoint(
    set(test_inv["file"])
)

train_inv.to_csv(
    OUT / "train_files.csv", index=False
)
test_inv.to_csv(
    OUT / "test_files.csv", index=False
)

print("Training files:", len(train_inv))
print("Testing files:", len(test_inv))

# ----------------------------------------
# 2. Proportional sampling
# ----------------------------------------

def load_sample(inv, target, split):
    frames = []
    total = inv["rows"].sum()

    for i, (_, row) in enumerate(
        inv.iterrows(), 1
    ):
        file = ROOT / row["file"]

        n = max(
            1,
            round(target * row["rows"] / total)
        )

        df = pd.read_csv(file)

        if df.empty:
            continue

        df = df.sample(
            n=min(n, len(df)),
            random_state=SEED + i
        )

        df = df.apply(
            pd.to_numeric, errors="coerce"
        )

        df = df.replace(
            [np.inf, -np.inf], np.nan
        )

        df["label"] = int(row["binary_label"])
        df["category"] = row["category"]
        df["source_file"] = row["file"]

        frames.append(df)

        if i % 10 == 0 or i == len(inv):
            print(
                f"{split}: {i}/{len(inv)} files",
                flush=True
            )

    return pd.concat(
        frames, ignore_index=True
    )

train = load_sample(
    train_inv, TRAIN_SIZE, "TRAIN"
)

test = load_sample(
    test_inv, TEST_SIZE, "TEST"
)

features = [
    c for c in train.columns
    if c not in [
        "label", "category", "source_file"
    ]
]

assert len(features) == 39

# ----------------------------------------
# 3. Data quality and leakage audit
# ----------------------------------------

audit = {
    "train_before_cleaning": len(train),
    "test_before_cleaning": len(test)
}

train = train.dropna(
    subset=features
).reset_index(drop=True)

test = test.dropna(
    subset=features
).reset_index(drop=True)

audit["train_after_cleaning"] = len(train)
audit["test_after_cleaning"] = len(test)

# Hash only feature values, not labels or metadata.

train_hash = pd.util.hash_pandas_object(
    train[features].astype("float64"),
    index=False
)

test_hash = pd.util.hash_pandas_object(
    test[features].astype("float64"),
    index=False
)

overlap = test_hash.isin(train_hash)

audit["cross_split_duplicate_rows"] = int(
    overlap.sum()
)

test = test.loc[
    ~overlap
].reset_index(drop=True)

audit["train_final"] = len(train)
audit["test_final"] = len(test)

X_train = train[features].to_numpy(
    dtype=np.float32
)

X_test = test[features].to_numpy(
    dtype=np.float32
)

y_train = train["label"].to_numpy()
y_test = test["label"].to_numpy()

assert len(np.unique(y_train)) == 2
assert len(np.unique(y_test)) == 2

audit["train_benign"] = int(
    (y_train == 0).sum()
)
audit["train_attack"] = int(
    (y_train == 1).sum()
)
audit["test_benign"] = int(
    (y_test == 0).sum()
)
audit["test_attack"] = int(
    (y_test == 1).sum()
)

with open(OUT / "data_audit.json", "w") as f:
    json.dump(audit, f, indent=2)

print("\nDATA AUDIT")
print(json.dumps(audit, indent=2))

train.groupby(
    ["category", "label"]
).size().to_csv(
    OUT / "train_distribution.csv"
)

test.groupby(
    ["category", "label"]
).size().to_csv(
    OUT / "test_distribution.csv"
)

# ----------------------------------------
# 4. Train models
# ----------------------------------------

models = {
    "Dummy": DummyClassifier(
        strategy="most_frequent"
    ),

    "DecisionTree": DecisionTreeClassifier(
        max_depth=15,
        min_samples_leaf=5,
        random_state=SEED
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=50,
        max_depth=15,
        min_samples_leaf=5,
        n_jobs=N_JOBS,
        random_state=SEED
    )
}

results = []
attack_results = []
prevalence_results = []

b = float((y_test == 0).mean())

for name, model in models.items():

    print(f"\nTraining {name}", flush=True)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    pred = model.predict(X_test)
    inference_time = time.perf_counter() - start

    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_test, pred)
    fpr = fp / (fp + tn)
    tpr = tp / (tp + fn)

    lower = max(0, (b - accuracy) / b)
    upper = min(1, (1 - accuracy) / b)

    bound_valid = bool(
        lower - 1e-10 <= fpr <= upper + 1e-10
    )

    assert bound_valid

    model_path = OUT / f"{name}.joblib"
    joblib.dump(model, model_path)

    record = {
        "model": name,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "benign_ratio": b,
        "accuracy": accuracy,
        "balanced_accuracy":
            balanced_accuracy_score(y_test, pred),
        "macro_f1":
            f1_score(y_test, pred, average="macro"),
        "mcc": matthews_corrcoef(y_test, pred),
        "precision":
            precision_score(y_test, pred,
                            zero_division=0),
        "tpr": tpr,
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr_lower_bound": lower,
        "fpr_upper_bound": upper,
        "bound_valid": bound_valid,
        "training_seconds": train_time,
        "inference_seconds": inference_time,
        "inference_us_per_sample":
            inference_time / len(y_test) * 1e6,
        "model_size_bytes":
            model_path.stat().st_size
    }

    results.append(record)

    pd.DataFrame(results).to_csv(
        OUT / "model_results.csv", index=False
    )

    print(json.dumps(record, indent=2))

    # Confusion matrix

    disp = ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred,
                         labels=[0, 1]),
        display_labels=["Benign", "Attack"]
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(
        FIG / f"confusion_{name}.pdf"
    )
    plt.close()

    # Per-attack detection and unseen attacks

    known = set(train["category"])

    evaluation = test[
        ["category", "label"]
    ].copy()

    evaluation["prediction"] = pred

    for category, group in evaluation.groupby(
        "category"
    ):
        if category == "Benign_Final":
            continue

        attack_results.append({
            "model": name,
            "category": category,
            "seen_in_training": category in known,
            "samples": len(group),
            "detection_rate":
                float(group["prediction"].mean())
        })

    # Prevalence sensitivity:
    # analytical projection assuming fixed TPR/FPR.

    for prevalence in [
        0.0001, 0.001, 0.01,
        0.05, 0.1, 0.5, 0.9
    ]:
        true_alerts = tpr * prevalence
        false_alerts = fpr * (1 - prevalence)

        denom = true_alerts + false_alerts

        ppv = (
            true_alerts / denom
            if denom > 0 else np.nan
        )

        prevalence_results.append({
            "model": name,
            "attack_prevalence": prevalence,
            "projected_precision": ppv,
            "false_alerts_per_100k":
                false_alerts * 100000
        })

    pd.DataFrame(attack_results).to_csv(
        OUT / "per_attack_results.csv",
        index=False
    )

    pd.DataFrame(prevalence_results).to_csv(
        OUT / "prevalence_results.csv",
        index=False
    )

# ----------------------------------------
# 5. Scientific figures
# ----------------------------------------

df = pd.DataFrame(results).set_index("model")

ax = df[
    ["accuracy", "balanced_accuracy", "macro_f1"]
].mul(100).plot.bar(
    figsize=(8, 4.5)
)

ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIG / "model_comparison.pdf")
plt.close()

ax = df[
    ["fpr", "fpr_upper_bound"]
].mul(100).plot.bar(
    figsize=(7, 4.5)
)

ax.set_ylabel("False-positive rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIG / "fpr_comparison.pdf")
plt.close()

pr = pd.DataFrame(prevalence_results)

for name, group in pr.groupby("model"):
    plt.plot(
        group["attack_prevalence"] * 100,
        group["projected_precision"] * 100,
        marker="o",
        label=name
    )

plt.xscale("log")
plt.xlabel("Attack prevalence (%)")
plt.ylabel("Projected alert precision (%)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(FIG / "prevalence_sensitivity.pdf")
plt.close()

# ----------------------------------------
# 6. Final results
# ----------------------------------------

print("\n" + "=" * 60)
print("FINAL EXPERIMENT RESULTS")
print("=" * 60)

print(df[[
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "mcc",
    "fpr",
    "tpr",
    "bound_valid",
    "training_seconds"
]].to_string())

print("\nEXPERIMENT COMPLETED SUCCESSFULLY")

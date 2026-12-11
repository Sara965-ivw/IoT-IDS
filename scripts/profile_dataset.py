import os
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["DATASET"])
OUT = Path("results")
OUT.mkdir(exist_ok=True)

CHUNK_SIZE = 100_000

files = sorted(ROOT.rglob("*.csv"))

if not files:
    raise RuntimeError("No CSV files found")

records = []
reference_columns = None
start = time.perf_counter()

print(f"Dataset: {ROOT}")
print(f"CSV files: {len(files)}")

for i, file in enumerate(files, 1):

    category = file.relative_to(ROOT).parts[0]
    binary_label = int(category != "Benign_Final")

    columns = pd.read_csv(file, nrows=0).columns.tolist()

    if reference_columns is None:
        reference_columns = columns

    schema_match = columns == reference_columns

    rows = 0
    missing = 0
    infinite = 0
    invalid = 0

    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE
    ):
        rows += len(chunk)

        numeric = chunk.apply(
            pd.to_numeric,
            errors="coerce"
        )

        missing += int(
            chunk.isna().sum().sum()
        )

        invalid += int(
            (numeric.isna() & chunk.notna())
            .sum().sum()
        )

        infinite += int(
            np.isinf(
                numeric.to_numpy(dtype=float)
            ).sum()
        )

    digest = hashlib.sha256()

    with open(file, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    records.append({
        "file": str(file.relative_to(ROOT)),
        "category": category,
        "binary_label": binary_label,
        "rows": rows,
        "features": len(columns),
        "schema_match": schema_match,
        "missing_values": missing,
        "invalid_values": invalid,
        "infinite_values": infinite,
        "size_bytes": file.stat().st_size,
        "sha256": digest.hexdigest()
    })

    print(
        f"[{i}/{len(files)}] "
        f"{category} | "
        f"{file.name} | "
        f"rows={rows:,}",
        flush=True
    )

    # Save progress after every file
    pd.DataFrame(records).to_csv(
        OUT / "file_inventory.csv",
        index=False
    )

inventory = pd.DataFrame(records)

summary = inventory.groupby("category").agg(
    files=("file", "count"),
    samples=("rows", "sum"),
    missing=("missing_values", "sum"),
    invalid=("invalid_values", "sum"),
    infinite=("infinite_values", "sum")
).reset_index()

total = int(inventory["rows"].sum())

if total == 0:
    raise RuntimeError("Dataset contains no samples")

benign = int(
    inventory.loc[
        inventory["binary_label"] == 0,
        "rows"
    ].sum()
)

attack = total - benign

summary["percentage"] = (
    100 * summary["samples"] / total
)

summary.to_csv(
    OUT / "class_distribution.csv",
    index=False
)

duplicates = inventory[
    inventory.duplicated("sha256", keep=False)
]

duplicates.to_csv(
    OUT / "duplicate_files.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL DATASET PROFILE")
print("=" * 65)

print(summary.to_string(index=False))

print(f"\nTotal files: {len(inventory):,}")
print(f"Total samples: {total:,}")
print(f"Benign samples: {benign:,}")
print(f"Attack samples: {attack:,}")

print(f"Benign ratio: {100*benign/total:.8f}%")
print(f"Attack ratio: {100*attack/total:.8f}%")

print(
    "Missing values:",
    inventory["missing_values"].sum()
)

print(
    "Invalid values:",
    inventory["invalid_values"].sum()
)

print(
    "Infinite values:",
    inventory["infinite_values"].sum()
)

print(
    "Schema mismatches:",
    (~inventory["schema_match"]).sum()
)

print(
    "Files with duplicate hashes:",
    len(duplicates)
)

print(
    f"Elapsed time: "
    f"{time.perf_counter()-start:.2f} seconds"
)

print("\nResults saved in results/")

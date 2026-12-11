# Beyond Benchmark Accuracy: IoT Intrusion Detection

A structured literature review, mathematical base-rate
analysis, and empirical evaluation of machine learning
for IoT intrusion detection (2020–2026).

## Research Overview

This research investigates the limitations of
accuracy-centric evaluation in highly imbalanced
IoT intrusion detection benchmarks.

## Key Contributions

- Structured review of 34 selected research records.
- Mathematical derivation of feasible false-positive
  rate bounds.
- Empirical characterization of 46,776,700 samples
  from CICIoT2023.
- File-separated machine learning evaluation.
- Cross-split feature duplication audit.
- Withheld attack-category generalization analysis.
- Operational attack-prevalence sensitivity analysis.

## Dataset

| Property | Value |
|---|---:|
| Total samples | 46,776,700 |
| CSV files | 309 |
| Attack categories | 33 |
| Network features | 39 |
| Benign samples | 1,098,191 |
| Attack samples | 45,678,509 |
| Training samples | 149,994 |
| Testing samples | 48,238 |

## Experimental Results

| Model | Accuracy | Balanced Accuracy | FPR | TPR |
|---|---:|---:|---:|---:|
| Dummy | 98.73% | 50.00% | 100% | 100% |
| Decision Tree | 89.99% | 94.61% | 0.65% | 89.86% |
| Random Forest | 89.96% | 94.91% | 0.00% | 89.83% |

The majority-class classifier achieved the highest
accuracy despite misclassifying every benign sample.

Random Forest achieved zero observed false positives
among 613 benign test samples, but missed 4,845
attack samples.

## Generalization

| Model | Seen Categories | Withheld Categories |
|---|---:|---:|
| Decision Tree | 97.90% | 13.36% |
| Random Forest | 97.97% | 12.35% |

## Repository Structure

- `scripts/` — Dataset profiling and ML experiments.
- `results/` — Experimental metrics and data audits.
- `figures/` — Scientific plots and confusion matrices.
- `requirements.txt` — Python dependencies.

## Reproducibility

Download and extract the CICIoT2023 CSV dataset
from the Canadian Institute for Cybersecurity.

https://www.unb.ca/cic/datasets/iotdataset-2023.html

Set up the Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure the dataset location and run:

```bash
export DATASET="/path/to/CSV"
python scripts/profile_dataset.py
python scripts/run_experiment.py
```

## Limitations

- Single experimental split and random seed (42).
- File separation does not guarantee capture independence.
- Sampled training and testing subsets.
- Zero observed FPR does not establish zero operational FPR.
- Prevalence projections assume fixed TPR and FPR.
- Withheld attack categories are not real-world zero-day attacks.

## Authors

- Sara M. Alshehri — First and Corresponding Author
- Tahani Alshehri
- Sadeem Alghamdi

Department of Computer Engineering  
King Khalid University, Saudi Arabia

## Research Areas

IoT Security · Machine Learning · Intrusion Detection ·
Cybersecurity · Statistical Evaluation · Reproducible Research


# CodeMind TrustAI (v2.0)

A scientifically defensible, decoupled **Trustworthy Toxicity Classification** research prototype built on the official **WILDS CivilComments** benchmark (448,000 samples).

## Core Architecture
1. **Toxicity Classifier (v2.0 Hybrid):** 50/50 ensemble of Word TF-IDF (`SGDClassifier`, 100k features) + Group-Balanced Dense Classifier (`all-MiniLM-L6-v2` 384-dim embeddings with non-toxic identity upweighting).
2. **Decoupled Semantic OOD Detector:** `kNN Cosine Distance (k=20)` over `all-MiniLM-L6-v2` embeddings (locked at 95th percentile of ID-Val = `0.64913`).
3. **Trust Decision Engine (`ACCEPT` / `HUMAN_REVIEW` / `REJECT`):** Abstains on unfamiliar OOD inputs and borderline uncertainty cases (`|p - thresh| <= 0.10`).

## Key Held-Out Test Results
- **Semantic OOD Detection (`kNN Cosine, k=20`):**
  - Far-OOD (`AG News`): **AUROC 0.9280**, AUPR 0.7961, OOD Detection **59.80%** at 4.58% ID False Alarm.
  - Near-OOD (`Yelp Reviews`): **AUROC 0.8989**, AUPR 0.6091, OOD Detection **24.07%** at 4.58% ID False Alarm.
  - Negative baselines: Classifier Entropy & Energy inverted (`AUROC 0.25-0.32`), proving decoupled OOD detection is mandatory.
- **Fairness & Bias Mitigation (Held-Out Test, N=5,000 aligned):**
  - v1.0 TF-IDF Baseline: ROC-AUC `0.9041`, Worst-Group FPR `42.86 (black)`, Worst-Group Acc `66.08 (white)`.
  - v2.0 Hybrid Debiased: ROC-AUC `0.8979`, Worst-Group FPR `28.57 (black)`, Worst-Group Acc `71.43 (black)`.
- **Unified TrustAI v2.0 Pipeline (Held-Out ID-Test):**
  - Accept: `71.14%` | Review: `24.28%` | Reject (OOD): `4.58%`
  - Automatic Error: `4.69%` | Automatic F1: `0.7002` | Worst-Group FPR (Accepted): `25.49%`

## Reproducibility
All models, locked thresholds, embeddings, CSV reports, and plots (`reports/trustai_research_summary.png`) are included in this release package.

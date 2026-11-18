# Reliability aware evaluation of infrared and visible image fusion

Code, frozen data split and results for a controlled study of how reliable infrared and visible image fusion
benchmarks are: scene leakage in MSRS, training-seed versus scene-sampling uncertainty, loss-weight sensitivity,
and the validity of standard fusion quality scores.

## Contents
- `notebook/Fusion_Reliability_MAIN_FINAL.ipynb`: the complete pipeline for Kaggle or Colab. Modes: `grouping_only`,
  `smoke`, `pilot`, `main` (training), `final` (one-time evaluation of the sealed test scenes) and `extend`
  (post hoc leakage and RoadScene experiments).
- `data/msrs_scene_separated_split.csv`: the frozen scene-grouped split of MSRS (train 1,009, development 218,
  test 217 images) with the main, conservative and liberal scene groups; `data/grouping_rules.json` gives the rules.
- `results/final/`: all confirmatory results on the sealed test scenes, evaluated once (see `unsealed.json`).
- `results/development/`: development-scene results and the run ledger.
- `results/extension/`: post hoc exploratory experiments: training-scene leakage (development scenes) and the RoadScene evaluation.
- `results/model_fingerprints.json`: SHA-256 fingerprints of every trained model (weights archived separately).
- `docs/`: the frozen analysis plan (version 1.0, 11 October 2026) and the final results report.

## Reproducing
Open the notebook on Kaggle (GPU T4 x2, Internet on). External code and data are fetched at pinned commits:
MSRS 5fa66e3, PIAFusion 10b5c59, RFN-Nest 76e4e05, CDDFuse 73681d2, RoadScene ab71420. They are not
redistributed here; RFN-Nest and CDDFuse carry no licence file. Training is deterministic: identical seeds give
byte-identical checkpoints with PyTorch 2.11.0+cu128 on an NVIDIA T4, which the fingerprints let you verify.
The notebook installs that exact build automatically on Kaggle and Colab (Kaggle switched to 2.11.0+cu130 in
November 2026). One extension model, the third leaky RFN-Nest seed, was trained under 2.11.0+cu130 after that
change; its fingerprint entry records the build.

## Citation
Add the article reference here after publication.

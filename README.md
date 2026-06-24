# MOF-Bandgap-ML

**Predicting Metal-Organic Framework Properties with an Interpretable Multi-Task Graph Neural Network**

This repository provides the full pipeline for training a Crystal Graph Convolutional Neural Network (CGCNN) to simultaneously predict three key MOF properties — **band gap (Eg)**, **pore-limiting diameter (PLD)**, and **void fraction (VF)** — with integrated SHAP-based interpretability analysis.

---

## Highlights

- Multi-task CGCNN trained on **20,353 MOF structures** from the [QMOF database](https://github.com/Andrew-S-Rosen/QMOF)
- Simultaneous prediction of electronic and geometric properties with a shared graph encoder
- SHAP analysis reveals which structural descriptors (geometry, metal, linker) drive each property
- XGBoost baseline for comparison
- Fully reproducible: fixed random seeds, documented hyperparameters

---

## Results

| Property | R²    | MAE         |
|----------|-------|-------------|
| Band gap (Eg) | 0.893 | 0.262 eV |
| Pore-limiting diameter (PLD) | 0.917 | 0.560 Å |
| Void fraction (VF) | 0.931 | 0.025 |

---

## Repository Structure

```
MOF-Bandgap-ML/
│
├── 01_prepare_data.py          # Load QMOF database, extract labels, split dataset
├── 02_train_gnn.py             # Train CGCNN (single-task or multi-task)
├── 03_plot_results.py          # Parity plots and training curves
├── 04_descriptors_xgb.py       # XGBoost baseline with hand-crafted descriptors
├── 05_shap_contributions.py    # SHAP analysis and feature importance plots
│
├── CGCNN-3Target/
│   ├── model.py                # CGCNN model definition (multi-task, 3 outputs)
│   ├── graph_build.py          # Crystal graph construction via pymatgen
│   ├── train.py                # Training loop
│   ├── evaluate.py             # Test set evaluation
│   ├── plot_parity.py          # Parity plot generation
│   └── plot_training.py        # Training/validation loss curves
│
├── CGCNN-4k-MultiTask/
│   ├── train_multitask.py      # Multi-task training on 4,000-structure dataset
│   └── plot_results.py         # Results visualisation
│
├── Multi-Target-20k/
│   ├── multi_target_shap.py    # SHAP analysis for 20k multi-task model
│   ├── four_target_shap.py     # Extended SHAP (4-target variant)
│   ├── landscape_umap.py       # UMAP embedding of MOF chemical space
│   ├── plot_landscape.py       # Chemical landscape visualisation
│   ├── plot_landscape_split.py # Split landscape by property range
│   ├── make_report4.py         # Summary report generation
│   └── zeopp_batch.py          # Batch Zeo++ calculations for void fraction
│
└── .gitignore
```

---

## Requirements

```
Python >= 3.8
torch
torch-geometric
pymatgen
shap
xgboost
scikit-learn
matplotlib
seaborn
```

Install all dependencies:

```bash
pip install torch torch-geometric pymatgen shap xgboost scikit-learn matplotlib seaborn
```

> For Zeo++ (void fraction calculation), see [zeoplusplus.org](http://www.zeoplusplus.org) or install via `pyzeo`.

---

## Data

All MOF structures and property labels are sourced from the **QMOF database**:

> Rosen, A. S. et al. *Machine learning the quantum-chemical properties of metal–organic frameworks for accelerated materials discovery.* Matter 4, 1578–1597 (2021). https://doi.org/10.1016/j.matt.2021.02.015

- **Band gap**: extracted from `outputs.pbe.bandgap` (DFT-PBE level)
- **PLD**: extracted from `info.pld`
- **Void fraction**: independently computed using Zeo++ (`zeopp_batch.py`)

Download the QMOF database from: https://github.com/Andrew-S-Rosen/QMOF

---

## Quick Start

**1. Prepare the dataset**
```bash
python 01_prepare_data.py
```

**2. Train the multi-task CGCNN**
```bash
python 02_train_gnn.py
```

**3. Evaluate and plot results**
```bash
python 03_plot_results.py
```

**4. Run SHAP interpretability analysis**
```bash
python 05_shap_contributions.py
```

---

## Key Hyperparameters

| Parameter | 4k dataset | 20k dataset |
|-----------|-----------|-------------|
| Cutoff radius | 6.0 Å | 8.0 Å |
| Gaussian bins | 40 | 41 |
| Optimiser | AdamW | Adam |
| Learning rate | 8 × 10⁻³ | 1 × 10⁻³ |
| Batch size | 128 | 64 |
| Max epochs | 30 | 200 |
| Early stopping | — | patience = 25 |
| Random seed | 42 | fixed |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{mof_gnn_2025,
  title   = {Predicting MOF Properties with an Interpretable Multi-Task Graph Neural Network},
  author  = {[Author Names]},
  journal = {[Journal]},
  year    = {2025},
  url     = {https://github.com/mpx521/MOF-Bandgap-ML}
}
```

> Citation will be updated upon publication.

---

## License

This project is released under the [MIT License](LICENSE).

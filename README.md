# Drift-Aware Neural Network Committees for Contextual Bandits

### Reproducing and Extending NeuralBandit

**Authors:** Geping Cai and Honggu Zhou  
**Course:** COMS 4726 — Deep Learning for Data Science  
**Institution:** Columbia University  
**Semester:** Fall 2026

[Final Project Paper](COMS4726_Deep_Learning_for_DS_Final_Project.pdf)

## 1. Project Overview

This project reproduces and extends the NeuralBandit framework proposed by Allesiardo, Féraud, and Bouneffouf (2014) for contextual bandit problems.

Using the Forest Cover Type dataset, we reproduce the original methods and evaluate their performance in stationary and non-stationary environments. We investigate three limitations: instability in importance-weighted neural network updates, feedback-selection bias in NeuralBandit3, and slow adaptation to concept drift.

We propose Drift-Aware NeuralBandit (DA-NB), which combines Page–Hinkley drift detection, adaptive exploration, and EXP3 model-selection resetting while retaining the trained neural network weights.

## 2. Main Results

### Stationary Environment

| Algorithm | Original Paper (%) | Our Accuracy (%) |
|---|---:|---:|
| Banditron | 57.0 | 58.7 |
| LinUCB | 72.0 | 72.2 |
| CTS | 73.0 | 72.1 |
| NB2 | 76.0 | 61.7 |
| NB2-capped | — | 76.7 |
| NB3 | 73.0 | 42.1 |
| DA-NB | — | 76.6 |

### Non-Stationary Environment

In the original experimental runs, compared with NB2-capped, DA-NB achieves:

- A 7.5% reduction in cumulative reference regret.
- Approximately 7% shorter recovery time after concept drift.
- An improvement of approximately 11 percentage points in mean post-drift dip accuracy.
- Comparable stationary accuracy (76.6% versus 76.7%).

In the original ablation study, EXP3 resetting alone achieves the largest reduction in cumulative reference regret (9.3%) and recovery time (23%) among the evaluated non-oracle variants.

Detailed experimental results are available in:

- [Original experimental results](results_extension_full/summary.csv)
- [Independent full rerun results](results_rerun_full/summary.csv)

The results reported above correspond to the original archived experimental runs used in the paper. See Section 10 for additional reproducibility observations.

## 3. Repository Structure

## 3. Repository Structure

| File or Directory | Description |
|---|---|
| `neuralbandit_extended.py` | Main implementation, reproduction, DA-NB, and ablation experiments |
| `make_paper_figures.py` | Generates the figures used in the paper |
| `results_extension_full/` | Original experimental results and summary statistics used in the paper |
| `results_rerun_full/` | Independent full experimental rerun on a second machine |
| `fig_reproduction.pdf` | Reproduction results |
| `fig_extension.pdf` | DA-NB experimental results |
| `COMS4726_Deep_Learning_for_DS_Final_Project.pdf` | Research paper |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Git exclusion rules |
| `LICENSE` | MIT License |

## 4. Environment and Installation

The original experimental runs reported in the paper were conducted using Python 3.10.9 with the following package versions:

| Package | Version |
|---|---|
| NumPy | 1.23.5 |
| pandas | 1.5.3 |
| scikit-learn | 1.2.1 |
| Matplotlib | 3.7.0 |
| SciPy | 1.10.0 |

Clone the repository:

    git clone https://github.com/sophia-cai689/coms4726-deeplearningfords-finalproject.git
    cd coms4726-deeplearningfords-finalproject
    
Alternatively, download the repository using GitHub's Code > Download ZIP option, extract the archive, and navigate to the extracted project directory.

Create and activate a virtual environment using Python 3.10:

    python3.10 -m venv .venv
    source .venv/bin/activate

Install the dependencies:

    python -m pip install -r requirements.txt

## 5. Dataset

We use the Forest Cover Type dataset, which contains 581,012 observations, 54 original features, and seven classes.

The dataset is automatically downloaded using `sklearn.datasets.fetch_covtype`. Following the original study, the continuous features are discretized, resulting in 94 binary input features.

No manual dataset download is required. An internet connection is needed for the initial dataset download.

## 6. Reproducing the Results

All commands below should be executed from the repository root after installing the required dependencies.

### Option A: Generate Paper Figures from Saved Results

The repository includes the original saved experimental runs in `results_extension_full/`, allowing the paper figures to be regenerated without rerunning the full experiments.

Run:

    python make_paper_figures.py

The following figures are generated in the repository root:

- `fig_reproduction.pdf`
- `fig_extension.pdf`

The original experimental summary is available in [summary.csv](results_extension_full/summary.csv).

### Option B: Quick Test

To verify that the implementation runs correctly, execute:

    python neuralbandit_extended.py --quick

The quick configuration uses:

- One random seed.
- 20,000 stationary iterations.
- 30,000 non-stationary iterations.
- A drift interval of 10,000 iterations.

Results are saved in `results_extension_quick/`.

This configuration is intended for functionality testing and does not reproduce the numerical results reported in the paper.

### Option C: Full Experiments

To run the full experimental configuration, execute:

    python neuralbandit_extended.py

The full configuration uses:

- Three random seeds: 0, 1, and 2.
- 1,000,000 stationary iterations per run.
- 1,500,000 non-stationary iterations per run.
- Abrupt concept drift every 500,000 iterations.
- Ten algorithms across both environments.

The full experiment takes approximately two hours on our original computing environment, although runtime may vary depending on hardware.

Results are saved in `results_extension_full/`.

#### Using Cached Results

The implementation automatically reuses compatible cached results. If the original experimental results are present and compatible, the script may finish within seconds without rerunning the experiments.

#### Running from Scratch

To reproduce the experiments entirely from scratch, first move the existing results folder to a backup location.

Ensure that `results_extension_full_backup/` does not already exist before running:

    mv results_extension_full results_extension_full_backup
    python neuralbandit_extended.py
    python make_paper_figures.py

Keep the backup folder to preserve the original experimental results used in the paper.

The fresh run generates new results in `results_extension_full/`. Running `make_paper_figures.py` afterward regenerates the figures in the repository root using the new results and may overwrite the existing figure files.

Exact numerical agreement with the archived results is not guaranteed across computing environments, even when the same random seeds and package versions are used.

An independent full rerun is separately archived in `results_rerun_full/`. See Section 10 for additional reproducibility observations.

## 7. Algorithms

The full experimental configuration includes:

| Algorithm | Description |
|---|---|
| Banditron | Online multiclass bandit baseline |
| LinUCB | Linear upper confidence bound baseline |
| CTS | Contextual Thompson Sampling |
| NB2 | NeuralBandit2 with uncapped importance weights |
| NB3 | NeuralBandit3 with per-action model selection |
| NB2-capped | NeuralBandit2 with capped importance weights |
| DA-NB | Drift detection, adaptive exploration, and EXP3 resetting |
| DA-NB-explore | Adaptive exploration only |
| DA-NB-reset | EXP3 resetting only |
| DA-NB-oracle | Diagnostic variant with known drift times |

## 8. Hyperparameters and Implementation Details

| Parameter | Value |
|---|---:|
| Base exploration rate | 0.005 |
| EXP3 exploration rate | 0.1 |
| Maximum adaptive exploration rate | 0.05 |
| Exploration decay constant | 20,000 |
| Page–Hinkley tolerance | 0.005 |
| Page–Hinkley threshold | 50 |
| EXP3 reset factor | 0 |
| Importance-weight cap | 10 |
| Reference accuracy for regret | 0.93 |

The neural network committee evaluates 15 configurations, combining hidden layer sizes of 1, 5, 25, 50, and 100 with learning rates of 0.01, 0.1, and 1.0.

We use three random seeds rather than the original paper's ten due to computational constraints. Importance-weight capping is a deliberate stabilization modification. The NB3 implementation uses prediction accuracy as the EXP3 feedback signal.

DA-NB retains the trained neural network weights when concept drift is detected. Only the exploration schedule and EXP3 model-selection weights are adjusted.

## 9. Evaluation Metrics

The experiments report:

- Final accuracy: mean reward over the last 100,000 iterations in the full configuration.
- Standard deviation of final accuracy across random seeds.
- Cumulative reference regret relative to a fixed 93% reference accuracy, rather than an established optimal policy.
- Non-greedy action rate.
- Computational runtime.
- Pre-drift accuracy: mean reward over the 100,000 iterations preceding each drift.
- Dip accuracy: minimum 10,000-iteration rolling accuracy over windows entirely within the post-drift segment.
- Recovery time: the number of iterations from the drift to the end of the first 10,000-iteration rolling window whose accuracy is at least the pre-drift accuracy minus 0.02.
- Number of unrecovered drift events. For the capped mean recovery time, events without recovery are assigned 500,000 iterations in the full configuration.
- Drift detection delay, false alarms, and missed detections.

Pre-drift accuracy, dip accuracy, and capped recovery time are averaged over six drift events (three random seeds and two drifts per seed) in the full configuration.

The reproduction and extension figures can be viewed directly:

- [Reproduction Results](fig_reproduction.pdf)
- [DA-NB Extension Results](fig_extension.pdf)

## 10. Reproducibility Notes

### Cached Results

Each experimental run is cached using a fingerprint of the experimental configuration and source code. This allows interrupted experiments to resume without mixing incompatible results.

Changing the main Python script may invalidate existing cached results. The original experimental results used to generate the reported tables and figures are included in `results_extension_full/` to facilitate verification.

### Numerical Reproducibility

All experiments use fixed random seeds. However, exact numerical results may vary across hardware platforms, operating systems, and numerical library builds, even with identical source code and package versions.

One possible explanation is that small floating-point differences affect discrete action selection and EXP3 model selection, leading to different subsequent updates and learning trajectories in the neural committee algorithms.

The reported paper results correspond to the original archived experimental runs. The quick test verifies implementation functionality, while the full configuration enables independent experimental reproduction.

### Independent Reproduction

An independent full rerun on a second machine reproduced the main qualitative findings. The three conventional baselines produced identical reported accuracy and regret values, while some neural committee variants exhibited numerical differences, particularly NB3 in the non-stationary setting.

The following table compares DA-NB with NB2-capped across the original and independent experimental runs:

| Metric | Original Run | Independent Rerun |
|---|---:|---:|
| Cumulative reference regret reduction | 7.5% | 12.44% |
| Post-drift dip accuracy improvement | +10.8 pp | +9.17 pp |
| Recovery time reduction | 7.1% | 25.55% |
| Stationary accuracy difference | -0.1 pp | -0.09 pp |

*pp denotes percentage points.*

Both runs show that DA-NB reduces cumulative reference regret, improves post-drift dip accuracy, and shortens recovery time while maintaining comparable stationary accuracy.

The reset-only variant achieves the lowest cumulative reference regret among the evaluated non-oracle variants in both runs, although the recovery-time ranking differs.

These observations provide additional evidence supporting the main qualitative findings while highlighting the limitations of exact numerical reproducibility across computing environments.

### Archived Experimental Results

Both sets of experimental results are preserved separately in the repository:

- [`results_extension_full/`](results_extension_full/): Original experimental runs used to generate the tables and figures reported in the paper.
- [`results_rerun_full/`](results_rerun_full/): Independent full experimental rerun on a second machine.

The corresponding summary files are:

- [Original experimental summary](results_extension_full/summary.csv)
- [Independent rerun summary](results_rerun_full/summary.csv)

The original results remain the reference for the reported paper values and figures. The independent rerun is provided as additional reproducibility evidence.

## 11. Reference

Allesiardo, R., Féraud, R., and Bouneffouf, D. (2014). A Neural Networks Committee for the Contextual Bandit Problem. In Neural Information Processing (ICONIP 2014), Lecture Notes in Computer Science, Vol. 8834, pp. 374–381. Springer.

## 12. License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

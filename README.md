# Automation of Surgical Subtasks Using Reinforcement Learning in SurRoL

**A Comparative Analysis of HER-Enhanced Algorithms**
*Master's Thesis — Klevis Filaj, MSc Robotics and AI*

---

## Project Overview

This repository contains the full experimental code, custom algorithm implementations, new simulation tasks, and analysis pipeline for a Master's thesis that investigates the automation of surgical subtasks using deep reinforcement learning. The study compares three RL algorithms — **HER + TD3**, **HER + SAC**, and a **DDPG baseline** — across a suite of surgical manipulation tasks from the [SurRoL](https://github.com/med-air/SurRoL) simulation platform.

---

## Research Objective

> *Can Hindsight Experience Replay (HER) combined with state-of-the-art off-policy algorithms (TD3, SAC) outperform the standard DDPG baseline in sparse-reward surgical robotics tasks?*

The thesis evaluates:

- **HER + DDPG** — original OpenAI Baselines implementation
- **HER + TD3** — custom implementation extending OpenAI's HER codebase
- **HER + SAC** — custom implementation extending OpenAI's HER codebase

Across 9 SurRoL surgical tasks, including two novel tasks introduced in this thesis (NeedleLift and NeedleRotate).

---

## Repository Structure

```
master-project/
├── baselines/                         # OpenAI Baselines (modified)
│   └── baselines/
│       └── her/
│           ├── her.py                 # Main HER training entrypoint (TD3/SAC/DDPG dispatch)
│           ├── her_td3.py             # HER + TD3 training loop & CLI
│           ├── td3.py                 # TD3 algorithm implementation
│           ├── td3_learn.py           # TD3 learning utilities
│           ├── actor_critic_td3.py    # TD3 actor-critic network
│           ├── sac.py                 # SAC algorithm implementation
│           ├── actor_critic_sac.py    # SAC actor-critic network
│           ├── ddpg.py                # Original DDPG implementation
│           ├── actor_critic.py        # DDPG actor-critic network
│           ├── her_sampler.py         # HER transition relabeling
│           ├── replay_buffer.py       # Replay buffer
│           ├── rollout.py             # Episode collection worker
│           ├── normalizer.py          # Observation/goal normalizer (MPI-aware)
│           ├── util.py                # Shared utilities
│           └── experiment/
│               ├── config.py          # DDPG hyperparameters
               ├── config_td3.py      # TD3 hyperparameters
               └── config_sac.py      # SAC hyperparameters
│
├── SurRoL/                            # SurRoL simulator (modified)
│   └── surrol/
│       ├── gym/__init__.py            # Gym environment registration
│       └── tasks/
│           ├── needle_reach.py        # Existing: NeedleReach-v0
│           ├── needle_pick.py         # Existing: NeedlePick-v0
│           ├── needle_regrasp_bimanual.py
           ├── needle_lift.py         # NEW: NeedleLift-v0  (thesis contribution)
           ├── needle_rotate.py       # NEW: NeedleRotate-v0 (thesis contribution)
│           ├── gauze_retrieve.py
│           ├── peg_transfer.py
│           ├── peg_transfer_bimanual.py
│           ├── ecm_reach.py
│           ├── ecm_misorient.py
│           ├── ecm_static_track.py
│           └── ecm_active_track.py
│
├── scripts/                           # Analysis and plotting pipeline
│   ├── main_analysis.py               # Main orchestrator
│   ├── data_loading.py                # CSV log loader
│   ├── analysis.py                    # Statistical analysis
│   ├── plotting.py                    # Learning curve plots
│   ├── export.py                      # LaTeX / CSV exporter
│   ├── needlepick_comparison_analysis.py
│   ├── config.json                    # Analysis configuration
│   ├── requirements.txt               # Analysis-only dependencies
│   └── README.md                      # Scripts documentation
│
├── results/                           # Generated outputs (pre-run)
│   ├── csv/                           # Aggregated learning curves
│   ├── ddpg/, her_ddpg/, her_sac/, her_td3/   # Per-algorithm results
│   ├── plots/                         # Statistical comparisons
│   ├── latex/                         # LaTeX tables
│   └── summary/                       # JSON experiment report
│
└── README.md                          # This file
```

---

## Dependency Requirements

| Component        | Version       | Notes                                         |
|-----------------|---------------|-----------------------------------------------|
| Python          | 3.6 – 3.7     | TF 1.14 requires Python ≤ 3.7                |
| TensorFlow      | 1.14.x        | `tensorflow.contrib` is required              |
| gym             | 0.15.4–0.15.7 | Newer versions break Baselines API            |
| pybullet        | ≥ 3.0.7       | SurRoL physics engine                         |
| mpi4py          | ≥ 2.0         | MPI parallelism for training                  |
| numpy           | 1.19–1.21     |                                               |
| scipy           | any           |                                               |
| pandas          | 1.0–1.3       | Analysis scripts                              |
| matplotlib      | 3.2–3.5       | Plotting                                      |
| seaborn         | 0.10–0.11     | Plotting                                      |
| roboticstoolbox-python | any   | SurRoL kinematics                             |
| opencv-python   | any           |                                               |
| imageio         | any           |                                               |
| click           | any           | CLI for training scripts                      |

---

## Installation

### 1. Create a Conda Environment

```bash
conda create -n surrol-rl python=3.7
conda activate surrol-rl
```

### 2. Install TensorFlow 1.14

```bash
# CPU-only (recommended for development/analysis)
pip install tensorflow==1.14.0

# GPU (if CUDA 10.0 is available)
pip install tensorflow-gpu==1.14.0
```

### 3. Install MPI

On Linux/macOS:
```bash
sudo apt-get install libopenmpi-dev   # Ubuntu/Debian
brew install open-mpi                 # macOS
pip install mpi4py
```

On Windows, MPI requires Microsoft MPI (MS-MPI):
```
# Download and install MS-MPI from:
# https://docs.microsoft.com/en-us/message-passing-interface/microsoft-mpi
pip install mpi4py
```

### 4. Install SurRoL

```bash
cd SurRoL
pip install -e .
cd ..
```

### 5. Install OpenAI Baselines

```bash
cd baselines
pip install -e .
cd ..
```

### 6. Install Analysis Dependencies

```bash
pip install -r scripts/requirements.txt
```

### Minimal One-Shot Installation (after conda env creation)

```bash
pip install tensorflow==1.14.0 mpi4py
pip install -e SurRoL/
pip install -e baselines/
pip install -r scripts/requirements.txt
```

---

## Running Training Experiments

> **Important:** Always ensure the `surrol` and `baselines` packages are importable before running. Run from the repository root.

### HER + TD3

```bash
python -m baselines.her.her_td3 \
    --env_name ECMReach-v0 \
    --seed 0 \
    --logdir logs/her_td3/ECMReach-v0/seed_0 \
    --n_epochs 200

python -m baselines.her.her_td3 \
    --env_name NeedlePick-v0 \
    --seed 1 \
    --logdir logs/her_td3/NeedlePick-v0/seed_1 \
    --n_epochs 200
```

### HER + SAC / HER + DDPG (via unified entrypoint)

```bash
# HER + SAC
python -m baselines.her.her \
    --env_name ECMReach-v0 \
    --algorithm sac \
    --seed 0 \
    --logdir logs/her_sac/ECMReach-v0/seed_0 \
    --n_epochs 200

# HER + DDPG (baseline)
python -m baselines.her.her \
    --env_name ECMReach-v0 \
    --algorithm ddpg \
    --seed 0 \
    --logdir logs/her_ddpg/ECMReach-v0/seed_0 \
    --n_epochs 200
```

### Multi-CPU MPI Training

```bash
mpirun -np 4 python -m baselines.her.her_td3 \
    --env_name NeedlePick-v0 \
    --num_cpu 4 \
    --seed 0 \
    --logdir logs/her_td3/NeedlePick-v0/seed_0 \
    --n_epochs 200
```

### New Tasks: NeedleLift and NeedleRotate

```bash
# NeedleLift-v0
python -m baselines.her.her_td3 \
    --env_name NeedleLift-v0 \
    --seed 0 \
    --logdir logs/her_td3/NeedleLift-v0/seed_0 \
    --n_epochs 300

# NeedleRotate-v0
python -m baselines.her.her_td3 \
    --env_name NeedleRotate-v0 \
    --seed 0 \
    --logdir logs/her_td3/NeedleRotate-v0/seed_0 \
    --n_epochs 300
```

---

## Reproducing Thesis Results

The thesis ran 3 seeds per algorithm per task. To reproduce:

```bash
# Example: ECMReach-v0 across all algorithms and seeds
for ALG in her_td3 her_sac her_ddpg ddpg; do
  for SEED in 0 1 2; do
    python -m baselines.her.${ALG} \
      --env_name ECMReach-v0 \
      --seed ${SEED} \
      --logdir logs/${ALG}/ECMReach-v0/seed_${SEED} \
      --n_epochs 200
  done
done
```

Full task list:
```
ECMReach-v0  NeedleReach-v0  NeedlePick-v0  GauzeRetrieve-v0
MisOrient-v0  StaticTrack-v0  NeedleRegrasp-v0
PegTransfer-v0  BiPegTransfer-v0
```

---

## Running the Analysis Pipeline

After training, update `scripts/config.json` to point to your logs directory, then:

```bash
cd scripts

# Full analysis (loads CSVs, computes stats, generates plots and LaTeX)
python main_analysis.py \
  --logs-path ../logs \
  --output-path ../results

# Specific algorithm subset
python main_analysis.py \
  --logs-path ../logs \
  --output-path ../results \
  --algorithms her_td3,her_sac,her_ddpg

# NeedlePick comparison only
python needlepick_comparison_analysis.py
```

> **Note:** Pass `--logs-path` and `--output-path` explicitly if your logs are not in the default `../logs` / `../results` directories, or edit `scripts/config.json`.

Generated outputs:
- `results/csv/` — aggregated learning curves per task/algorithm
- `results/plots/` — learning curve and statistical comparison plots
- `results/latex/` — publication-ready LaTeX tables
- `results/summary/experiment_report.json` — full JSON report

---

## New Tasks: NeedleLift and NeedleRotate

Two novel surgical manipulation tasks are introduced in this thesis and implemented in `SurRoL/surrol/tasks/`:

### NeedleLift-v0

| Property       | Value                                                  |
|----------------|--------------------------------------------------------|
| Objective      | Pick up a needle and lift it to a target height        |
| Goal space     | 3D target position (x, y, z)                           |
| Action space   | PSM1 end-effector delta position + gripper             |
| Success metric | Needle within 2 cm of goal with stable grasp           |
| Robot          | PSM1 (single arm)                                      |
| Max steps      | 50                                                     |

Skills required: grasping, vertical lifting, position control.

### NeedleRotate-v0

| Property       | Value                                                  |
|----------------|--------------------------------------------------------|
| Objective      | Rotate a grasped needle to a target yaw orientation    |
| Goal space     | Target yaw angle (radians)                             |
| Action space   | PSM1 end-effector delta pose + gripper                 |
| Success metric | Needle orientation within 8.6° (0.15 rad) of target   |
| Robot          | PSM1 (single arm)                                      |
| Max steps      | 50                                                     |

Skills required: in-hand manipulation, wrist dexterity, orientation control.


## Reproducibility Recommendations

### Environment Lockfile

After a working installation, generate a full lockfile:
```bash
conda env export --no-builds > environment.yml
pip freeze > requirements_full.txt
```

### Seed Control

Training seeds are set via `--seed` CLI argument and propagated to both the environment and TensorFlow via `set_global_seeds()`. Always record the seed used:

```bash
# Log seeds explicitly in your run script
for SEED in 0 1 2; do
  python -m baselines.her.her_td3 \
    --env_name ECMReach-v0 \
    --seed ${SEED} \
    --logdir logs/her_td3/ECMReach-v0/seed_${SEED}
done
```

### Experiment Logging

Training automatically writes `progress.csv` to the `--logdir`. Each row corresponds to one epoch and contains:
- `epoch`
- `test/success_rate`
- `test/mean_Q`
- `train/success_rate`
- Actor/critic losses

### Results Storage Convention

Use the following directory convention to keep results organized:
```
logs/
  <algorithm>/
    <env_name>/
      seed_<N>/
        progress.csv
        params.json
        policy_best.pkl
        policy_latest.pkl
```

---

## Post-Setup Testing Checklist

After completing installation, verify the following before running full experiments:

- [ ] **Python version**: `python --version` → should be 3.6 or 3.7
- [ ] **TensorFlow version**: `python -c "import tensorflow as tf; print(tf.__version__)"` → should be `1.14.x`
- [ ] **gym version**: `python -c "import gym; print(gym.__version__)"` → should be `0.15.x`
- [ ] **SurRoL import**: `python -c "import surrol"` → should succeed without errors
- [ ] **SurRoL env registration**: `python -c "import gym; import surrol; env = gym.make('ECMReach-v0'); print(env)"` → should create the environment
- [ ] **New task registration**: `python -c "import gym; import surrol; env = gym.make('NeedleLift-v0')"` → should succeed
- [ ] **Baselines import**: `python -c "from baselines.her.td3 import TD3"` → should succeed
- [ ] **config_td3 import**: `python -c "from baselines.her.experiment import config_td3"` → should succeed
- [ ] **MPI smoke test**: `mpirun -np 2 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank())"` → should print `0` and `1`
- [ ] **Short training run**: Run HER+TD3 on ECMReach-v0 for 5 epochs and confirm `progress.csv` is written
- [ ] **Analysis pipeline**: Run `python scripts/main_analysis.py --logs-path logs --output-path results_test` after a short run

---

## Citation

If you use this repository, please cite:

```
Filaj, K. (2025). Automation of Surgical Subtasks using Reinforcement Learning in SurRoL:
A Comparative Analysis of HER-Enhanced Algorithms. MSc Thesis, Robotics and AI.
```

Related works:
- [SurRoL: An Open-source RL Centered Surgical Robot Learning Platform](https://arxiv.org/abs/2108.13035)
- [Hindsight Experience Replay (Andrychowicz et al., 2017)](https://arxiv.org/abs/1707.01495)
- [TD3: Addressing Function Approximation Error in Actor-Critic Methods (Fujimoto et al., 2018)](https://arxiv.org/abs/1802.09477)
- [SAC: Off-Policy Maximum Entropy Deep RL (Haarnoja et al., 2018)](https://arxiv.org/abs/1801.01290)
- [OpenAI Baselines](https://github.com/openai/baselines)

---

## License

- `baselines/` — MIT License (OpenAI)
- `SurRoL/` — BSD-style License (Med-AIR, CUHK)
- `scripts/` and custom task/algorithm implementations — MIT License

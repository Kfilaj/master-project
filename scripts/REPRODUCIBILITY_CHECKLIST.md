# Reproducibility Checklist for MSc Thesis
**Student:** Klevis Filaj  
**Project:** Automation of Surgical Subtasks using Reinforcement Learning in SurRoL  
**Date:** September 2025

## 1. Environment Information

### 1.1 Operating System
- **OS:** Linux (specify distribution and version)
- **Architecture:** x86_64
- **Kernel Version:** (run `uname -r`)

### 1.2 Python Environment
- **Python Version:** (run `python --version`)
- **Virtual Environment:** (specify if using conda, venv, etc.)
- **Requirements File:** Located at `/requirements.txt`

### 1.3 Hardware Specifications
- **CPU:** (specify processor)
- **RAM:** (specify amount)
- **GPU:** (specify if used, including CUDA version)
- **Storage:** (specify available space)

## 2. Software Dependencies

### 2.1 Core Dependencies
- [ ] **SurRoL:** Version _____ (commit hash: _______)
- [ ] **OpenAI Baselines:** Version _____ (commit hash: _______)
- [ ] **OpenAI Gym:** Version _____
- [ ] **PyTorch:** Version _____ (if applicable)
- [ ] **TensorFlow:** Version _____ (if applicable)

### 2.2 Analysis Dependencies
- [ ] **pandas:** Version _____
- [ ] **numpy:** Version _____
- [ ] **matplotlib:** Version _____
- [ ] **seaborn:** Version _____
- [ ] **scipy:** Version _____

### 2.3 Dependency Installation
```bash
# Record exact installation commands used
pip install -r requirements.txt
# OR
conda env create -f environment.yml
```

## 3. Repository Information

### 3.1 Main Repository
- **Repository URL:** https://github.com/openai/baselines
- **Branch:** klevis
- **Commit Hash:** _____________________
- **Local Modifications:** (describe any changes made)

### 3.2 SurRoL Environment
- **Repository URL:** _____________________
- **Branch:** _____________________
- **Commit Hash:** _____________________
- **Installation Path:** _____________________

### 3.3 Custom Code
- **Analysis Scripts Location:** `/home/klevisfilaj/scripts/`
- **Experiment Logs Location:** `/home/klevisfilaj/thesis/logs/`
- **Results Location:** `/home/klevisfilaj/results/`

## 4. Experiment Configuration

### 4.1 Algorithms Tested
- [ ] **DDPG** (baseline)
- [ ] **HER + DDPG**
- [ ] **HER + SAC**
- [ ] **HER + TD3**

### 4.2 Tasks and Seeds
- [ ] **Main Tasks (5 seeds each):**
  - ECMReach-v0: seeds 0, 1, 2, 3, 4
  - NeedleReach-v0: seeds 0, 1, 2, 3, 4

- [ ] **Additional Tasks (1 seed each):**
  - BiPegTransfer-v0: seed 0
  - GauzeRetrieve-v0: seed 0
  - MisOrient-v0: seed 0
  - NeedlePick-v0: seed 0
  - NeedleRegrasp-v0: seed 0
  - PegTransfer-v0: seed 0
  - StaticTrack-v0: seed 0

### 4.3 Hyperparameters
Document key hyperparameters for each algorithm:

#### DDPG
```json
{
  "Q_lr": 0.001,
  "pi_lr": 0.001,
  "buffer_size": 1000000,
  "polyak": 0.95,
  "action_l2": 1.0,
  "clip_obs": 200.0,
  "policy_noise": 0.2,
  "noise_clip": 0.5,
  "random_eps": 0.3,
  "noise_eps": 0.2
}
```

#### HER + DDPG
```json
{
  "Q_lr": 0.001,
  "pi_lr": 0.001,
  "buffer_size": 1000000,
  "polyak": 0.95,
  "replay_strategy": "future",
  "replay_k": 4,
  "n_cycles": 50,
  "rollout_batch_size": 2,
  "n_batches": 40,
  "batch_size": 256
}
```

#### HER + SAC
```json
{
  "_comment": "Document SAC-specific parameters"
}
```

#### HER + TD3
```json
{
  "_comment": "Document TD3-specific parameters"
}
```

### 4.4 Training Configuration
- **Total Environment Steps:** _____
- **Evaluation Frequency:** Every _____ steps
- **Number of Evaluation Episodes:** _____
- **Episode Length:** 50 steps
- **Training Time per Algorithm-Task:** Approximately _____ hours

## 5. Execution Scripts

### 5.1 Training Scripts
- [ ] **DDPG Training:** 
  - Script: `run_ddpg_[task].sh`
  - Command: `_____`

- [ ] **HER + DDPG Training:**
  - Script: `run_herddpg_[task].sh`
  - Command: `_____`

- [ ] **HER + SAC Training:**
  - Script: `run_hersac_[task].sh`
  - Command: `_____`

- [ ] **HER + TD3 Training:**
  - Script: `run_hertd3_[task].sh`
  - Command: `_____`

### 5.2 Analysis Scripts
- [ ] **Main Analysis:** `python scripts/main_analysis.py`
- [ ] **Data Loading:** `scripts/data_loading.py`
- [ ] **Statistical Analysis:** `scripts/analysis.py`
- [ ] **Plotting:** `scripts/plotting.py`
- [ ] **Export:** `scripts/export.py`

## 6. Data Organization

### 6.1 Log File Structure
```
logs/
├── ddpg/
│   ├── ECMReach-v0/
│   │   ├── seed_0/
│   │   │   ├── progress.csv
│   │   │   ├── 0.0.monitor.csv
│   │   │   ├── 0.1.monitor.csv
│   │   │   ├── log.txt
│   │   │   └── params.json
│   │   └── seed_1-4/ (similar structure)
│   └── NeedleReach-v0/ (similar structure)
├── her_ddpg/ (similar structure)
├── her_sac/ (similar structure)
└── her_td3/ (similar structure)
```

### 6.2 Results Structure
```
results/
├── summary/
├── plots/
├── latex/
├── csv/
└── [algorithm]/
    └── [task]/
```

## 7. Analysis Parameters

### 7.1 Key Metrics
- [ ] **Final Success Rate:** Last evaluation success rate
- [ ] **Area Under Curve (AUC):** Normalized learning curve area
- [ ] **Time to 80% Success:** Environment steps to reach 80% success
- [ ] **Convergence Analysis:** Final variance and slope

### 7.2 Statistical Analysis
- [ ] **Confidence Level:** 95%
- [ ] **Aggregation Method:** Mean ± Standard Deviation and Confidence Intervals
- [ ] **Seeds per Main Task:** 5
- [ ] **Seeds per Other Task:** 1

### 7.3 Visualization Parameters
- [ ] **Plot Style:** seaborn-v0_8
- [ ] **Figure DPI:** 300
- [ ] **Color Scheme:** Algorithm-specific colors
- [ ] **Error Bars:** Confidence intervals (95%)

## 8. Expected Results

### 8.1 Output Files
- [ ] **CSV Files:**
  - `experiment_summary.csv`
  - `learning_curves.csv`
  - Algorithm-specific CSV files

- [ ] **LaTeX Tables:**
  - `comprehensive_results.tex`
  - `final_success_comparison.tex`
  - `auc_comparison.tex`
  - `time_to_success.tex`

- [ ] **Plots:**
  - `main_tasks_learning_curves.pdf`
  - `other_tasks_learning_curves.pdf`
  - `final_performance_comparison.pdf`
  - `time_to_threshold.pdf`
  - `performance_distribution.pdf`
  - `comprehensive_dashboard.pdf`

- [ ] **Reports:**
  - `experiment_report.json`

### 8.2 Expected Runtime
- **Data Loading:** ~30 seconds
- **Analysis:** ~2-5 minutes
- **Plotting:** ~2-3 minutes
- **Export:** ~1 minute
- **Total:** ~5-10 minutes

## 9. Verification Steps

### 9.1 Data Integrity
- [ ] Verify all log files are present and complete
- [ ] Check that all seeds have been run for main tasks
- [ ] Confirm progress.csv files have expected columns
- [ ] Validate monitor.csv files contain episode data

### 9.2 Analysis Verification
- [ ] Run `python scripts/main_analysis.py --quick` for fast verification
- [ ] Check that all plots are generated successfully
- [ ] Verify LaTeX tables compile correctly
- [ ] Confirm CSV files contain expected data

### 9.3 Result Sanity Checks
- [ ] Success rates are between 0 and 1
- [ ] Learning curves show reasonable progression
- [ ] AUC scores are non-negative
- [ ] Time-to-success values are reasonable

## 10. Troubleshooting

### 10.1 Common Issues
- **Import Errors:** Ensure all dependencies are installed
- **Missing Files:** Check log file paths and structure
- **Memory Issues:** Reduce max_steps parameter if needed
- **Plot Display:** Ensure matplotlib backend is set correctly

### 10.2 Debug Commands
```bash
# Check data availability
python -c "from scripts.data_loading import ExperimentDataLoader; loader = ExperimentDataLoader(); print(loader.get_experiment_summary())"

# Test analysis on subset
python scripts/main_analysis.py --quick --tasks ECMReach-v0

# Verify dependencies
python -c "import pandas, numpy, matplotlib, seaborn; print('All dependencies available')"
```

## 11. Contact Information

- **Student:** Klevis Filaj
- **Supervisor:** [Supervisor Name]
- **Institution:** [Institution Name]
- **Email:** [Email Address]

## 12. Checklist Completion

### 12.1 Pre-Analysis
- [ ] All dependencies installed
- [ ] Repository cloned and configured
- [ ] Experiment logs verified
- [ ] Scripts tested

### 12.2 Post-Analysis
- [ ] Results generated successfully
- [ ] Output files verified
- [ ] Backup created
- [ ] Documentation updated

### 12.3 Final Verification
- [ ] Analysis reproducible from scratch
- [ ] All plots and tables correct
- [ ] Results match expectations
- [ ] Ready for thesis submission

---

**Date Completed:** _______________  
**Verified By:** ________________  
**Signature:** __________________
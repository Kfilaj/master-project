# MSc Thesis Analysis Toolkit

**Automated Analysis Pipeline for Surgical RL Experiments**

This toolkit provides a comprehensive analysis pipeline for Klevis Filaj's MSc thesis on "Automation of Surgical Subtasks using Reinforcement Learning in SurRoL".

## 📁 Project Structure

```
scripts/
├── main_analysis.py           # Main orchestration script
├── data_loading.py           # Data loading utilities
├── analysis.py               # Statistical analysis functions
├── plotting.py               # Visualization utilities  
├── export.py                 # Export and LaTeX generation
├── config.json               # Configuration template
├── requirements.txt          # Python dependencies
├── REPRODUCIBILITY_CHECKLIST.md  # Reproducibility documentation
└── README.md                 # This file

results/                      # Generated output
├── summary/                  # High-level summaries
├── plots/                    # All generated plots
├── latex/                    # LaTeX table files
├── csv/                      # Raw data exports
└── [algorithm]/              # Algorithm-specific results
    └── [task]/
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd /home/klevisfilaj/scripts
pip install -r requirements.txt
```

### 2. Run Complete Analysis
```bash
python main_analysis.py
```

### 3. Quick Test Run
```bash
python main_analysis.py --quick --tasks ECMReach-v0,NeedleReach-v0
```

## 📊 What This Pipeline Does

### Data Loading
- ✅ Parses `progress.csv` and `monitor.csv` from experiment logs
- ✅ Handles multiple seeds and aggregates across them
- ✅ Automatically detects available experiments
- ✅ Validates data integrity

### Statistical Analysis  
- ✅ Calculates mean, std, and 95% confidence intervals
- ✅ Computes Area Under Curve (AUC) for learning curves
- ✅ Determines time-to-80% success rate
- ✅ Analyzes convergence properties
- ✅ Aggregates results across seeds

### Visualizations
- ✅ Learning curves with confidence intervals
- ✅ Final performance comparisons (bar charts)
- ✅ Performance distributions (violin plots)
- ✅ Time-to-threshold comparisons
- ✅ Comprehensive summary dashboard

### Export Formats
- ✅ CSV files for raw data
- ✅ LaTeX-ready tables for thesis
- ✅ High-resolution PDF plots (300 DPI)
- ✅ JSON experiment reports
- ✅ Algorithm-specific detailed results

## 🎯 Experiment Setup

### Algorithms Analyzed
- **DDPG** (baseline)
- **HER + DDPG**
- **HER + SAC** 
- **HER + TD3**

### Tasks and Seeds
- **Main Tasks** (5 seeds each): ECMReach-v0, NeedleReach-v0
- **Other Tasks** (1 seed each): BiPegTransfer-v0, GauzeRetrieve-v0, MisOrient-v0, NeedlePick-v0, NeedleRegrasp-v0, PegTransfer-v0, StaticTrack-v0

### Expected Log Structure
```
logs/
├── ddpg/
├── her_ddpg/
├── her_sac/
└── her_td3/
    ├── ECMReach-v0/
    │   ├── seed_0/
    │   │   ├── progress.csv
    │   │   ├── 0.0.monitor.csv
    │   │   ├── log.txt
    │   │   └── params.json
    │   └── seed_1-4/
    └── NeedleReach-v0/
```

## 🔧 Configuration

### Command Line Options
```bash
python main_analysis.py [OPTIONS]

Options:
  --logs-path PATH        Path to logs directory (default: /home/klevisfilaj/thesis/logs)
  --output-path PATH      Output directory (default: /home/klevisfilaj/results)
  --algorithms LIST       Comma-separated algorithms (default: all)
  --tasks LIST           Comma-separated tasks (default: all)
  --max-steps INT        Max steps for AUC (default: 1000000)
  --config PATH          Configuration file path
  --quick                Quick mode (500k steps limit)
```

### Configuration File
Edit `config.json` to customize:
- File paths
- Algorithm/task selection  
- Analysis parameters
- Plotting preferences
- Color schemes

## 📈 Key Metrics Calculated

### Performance Metrics
- **Final Success Rate**: Success rate at end of training
- **Area Under Curve (AUC)**: Normalized learning curve area
- **Time to 80% Success**: Environment steps to reach 80% success
- **Maximum Success**: Peak success rate achieved

### Statistical Measures
- **Mean & Standard Deviation**: Across all seeds
- **95% Confidence Intervals**: For robust uncertainty quantification
- **Convergence Analysis**: Final variance and learning trends

## 📋 Output Files

### Generated Plots
- `main_tasks_learning_curves.pdf` - Learning curves for ECMReach-v0 and NeedleReach-v0
- `other_tasks_learning_curves.pdf` - Learning curves for additional tasks
- `final_performance_comparison.pdf` - Bar chart comparison
- `time_to_threshold.pdf` - Time-to-80% comparison
- `performance_distribution.pdf` - Violin plots showing seed variation
- `comprehensive_dashboard.pdf` - Multi-panel summary

### LaTeX Tables
- `comprehensive_results.tex` - Full results table
- `final_success_comparison.tex` - Final success rates
- `auc_comparison.tex` - AUC scores
- `time_to_success.tex` - Time-to-threshold results

### Data Files
- `experiment_summary.csv` - Aggregated metrics
- `learning_curves.csv` - Learning curve data points
- `experiment_report.json` - Machine-readable summary

## 🔍 Module Details

### `data_loading.py`
- `ExperimentDataLoader`: Main class for loading experiment data
- `load_experiment_data()`: Convenience function
- Handles missing files gracefully
- Validates data format and structure

### `analysis.py`  
- `ExperimentAnalyzer`: Statistical analysis engine
- Confidence interval calculations
- AUC computation with trapezoidal integration
- Time-to-threshold analysis
- Convergence metrics

### `plotting.py`
- `ExperimentPlotter`: Visualization engine  
- Publication-quality plots
- Customizable color schemes
- Error bars and confidence intervals
- Multi-panel dashboards

### `export.py`
- `ResultsExporter`: Export and LaTeX generation
- CSV data export
- LaTeX table formatting
- Directory organization
- Experiment reports

## 🐛 Troubleshooting

### Common Issues

**Import Errors**
```bash
pip install -r requirements.txt
```

**No Data Found**
- Check log file paths in configuration
- Verify log file structure matches expected format
- Run with `--logs-path` to specify correct location

**Memory Issues**
- Use `--quick` flag to reduce dataset size
- Reduce `--max-steps` parameter
- Process algorithms individually

**Plot Display Issues**
```python
import matplotlib
matplotlib.use('Agg')  # For headless systems
```

### Debug Commands
```bash
# Test data loading
python -c "from data_loading import ExperimentDataLoader; loader = ExperimentDataLoader(); print(loader.get_experiment_summary())"

# Verify dependencies
python -c "import pandas, numpy, matplotlib, seaborn, scipy; print('All dependencies OK')"

# Quick test run
python main_analysis.py --quick --algorithms her_ddpg --tasks ECMReach-v0
```

## 📊 Example Usage

### Basic Analysis
```python
from data_loading import load_experiment_data
from analysis import analyze_experiments
from plotting import create_all_plots
from export import export_all_results

# Load data
progress_data, monitor_data = load_experiment_data()

# Analyze
results = analyze_experiments(progress_data, monitor_data)

# Plot
plot_files = create_all_plots(
    results['learning_curves'],
    results['summary_metrics'], 
    progress_data,
    '/home/klevisfilaj/results/plots'
)

# Export
exported = export_all_results(
    results['learning_curves'],
    results['summary_metrics'],
    results['convergence'],
    progress_data
)
```

### Custom Analysis
```python
from analysis import ExperimentAnalyzer

analyzer = ExperimentAnalyzer(confidence_level=0.99)
summary = analyzer.calculate_summary_metrics(
    progress_data,
    max_steps=500000,
    success_threshold=0.9
)
```

## 📝 Reproducibility

This toolkit is designed for full reproducibility:

1. **Version Control**: All code is versioned
2. **Dependencies**: Exact versions in `requirements.txt`
3. **Configuration**: All parameters configurable/documented
4. **Seeds**: Fixed seeds for statistical analysis
5. **Documentation**: Complete checklist in `REPRODUCIBILITY_CHECKLIST.md`

## 🎓 Thesis Integration

### For LaTeX Thesis
Copy generated `.tex` files from `results/latex/` directly into your thesis:

```latex
\\input{results/latex/comprehensive_results.tex}
\\input{results/latex/final_success_comparison.tex}
```

### For Figures
Reference generated plots:
```latex
\\begin{figure}
\\centering
\\includegraphics[width=\\textwidth]{results/plots/comprehensive_dashboard.pdf}
\\caption{Comprehensive experimental results}
\\end{figure}
```

## 📞 Support

- **Documentation**: See `REPRODUCIBILITY_CHECKLIST.md` for detailed setup
- **Issues**: Check troubleshooting section above  
- **Configuration**: Modify `config.json` for custom analysis

---

**Created for:** Klevis Filaj's MSc Thesis  
**Project:** Surgical Subtask Automation using RL in SurRoL  
**Date:** September 2025
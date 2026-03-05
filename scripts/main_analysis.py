#!/usr/bin/env python3
"""
Main analysis script for Klevis Filaj's MSc thesis on surgical subtask automation.

This script orchestrates the complete analysis pipeline:
1. Load experiment data from logs
2. Perform statistical analysis and aggregation
3. Generate plots and visualizations
4. Export results to CSV and LaTeX formats
5. Create comprehensive reports

Usage:
    python main_analysis.py [options]

Options:
        parser.add_argument('--logs-path', type=str, default=DEFAULT_LOGS_PATH,
                        help='Path to logs directory')
    parser.add_argument('--output-path', type=str, default=DEFAULT_OUTPUT_PATH,
                        help='Path for output results')
    --algorithms: Comma-separated list of algorithms to analyze
    --tasks: Comma-separated list of tasks to analyze
    --max-steps: Maximum environment steps for analysis
    --config: Path to configuration file
"""

import sys
import os
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

# Environment variable defaults (resolve relative to repo root)
_repo_root = Path(__file__).parent.parent
DEFAULT_LOGS_PATH = os.environ.get('THESIS_LOGS', str(_repo_root / 'logs'))
DEFAULT_OUTPUT_PATH = os.environ.get('THESIS_OUT', str(_repo_root / 'results'))

# Add scripts directory to path
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))

# Import our modules
try:
    from data_loading import ExperimentDataLoader, load_experiment_data
    from analysis import ExperimentAnalyzer, analyze_experiments
    from plotting import ExperimentPlotter, create_task_specific_plots, create_advanced_analysis_plots
    from export import ResultsExporter, export_all_results
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all required dependencies are installed:")
    print("  pip install pandas numpy matplotlib seaborn")
    sys.exit(1)


class ThesisAnalysisPipeline:
    """Main pipeline for running the complete thesis analysis."""
    
    def __init__(self, config: Dict):
        """
        Initialize the analysis pipeline.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logs_path = config.get('logs_path', DEFAULT_LOGS_PATH)
        self.output_path = config.get('output_path', DEFAULT_OUTPUT_PATH)
        self.algorithms = config.get('algorithms', ['ddpg', 'her_ddpg', 'her_sac', 'her_td3'])
        self.tasks = config.get('tasks', None)  # None means all available
        self.max_steps = config.get('max_steps', None)
        
        # Initialize components
        self.data_loader = ExperimentDataLoader(self.logs_path)
        self.analyzer = ExperimentAnalyzer()
        self.plotter = ExperimentPlotter()
        self.exporter = ResultsExporter(self.output_path)
        
        # Results storage
        self.progress_data = None
        self.monitor_data = None
        self.analysis_results = None
        self.plot_files = None
        self.exported_files = None
    
    def load_data(self) -> bool:
        """
        Load all experiment data.
        
        Returns:
            True if data was loaded successfully, False otherwise
        """
        print("=" * 60)
        print("LOADING EXPERIMENT DATA")
        print("=" * 60)
        
        try:
            # Get available experiments
            experiments = self.data_loader.get_available_experiments()
            print(f"Available experiments:")
            for algo, tasks in experiments.items():
                print(f"  {algo}: {list(tasks.keys())}")
            
            # Load data
            print(f"\nLoading data from: {self.logs_path}")
            print(f"Algorithms: {self.algorithms}")
            print(f"Tasks: {self.tasks or 'all available'}")
            
            self.progress_data, self.monitor_data = load_experiment_data(
                self.logs_path, self.algorithms, self.tasks
            )
            
            if self.progress_data.empty:
                print("ERROR: No progress data loaded!")
                return False
            
            print(f"\nData loaded successfully:")
            print(f"  Progress data: {self.progress_data.shape[0]} rows")
            print(f"  Monitor data: {self.monitor_data.shape[0]} rows")
            
            # Show summary
            summary = self.data_loader.get_experiment_summary()
            print(f"\nExperiment summary:")
            print(summary.to_string(index=False))
            
            return True
            
        except Exception as e:
            print(f"ERROR loading data: {e}")
            return False
    
    def run_analysis(self) -> bool:
        """
        Run statistical analysis on the loaded data.
        
        Returns:
            True if analysis completed successfully, False otherwise
        """
        print("\n" + "=" * 60)
        print("RUNNING STATISTICAL ANALYSIS")
        print("=" * 60)
        
        try:
            print("Analyzing learning curves...")
            print("Calculating summary metrics...")
            print("Performing convergence analysis...")
            
            self.analysis_results = analyze_experiments(
                self.progress_data, 
                self.monitor_data, 
                max_steps=self.max_steps
            )
            
            print(f"\nAnalysis completed:")
            for key, df in self.analysis_results.items():
                print(f"  {key}: {df.shape[0]} rows")
            
            # Show sample results
            if not self.analysis_results['summary_metrics'].empty:
                print(f"\nSample summary metrics:")
                sample_cols = ['algorithm', 'task', 'final_success_mean', 'auc_score_mean']
                available_cols = [c for c in sample_cols if c in self.analysis_results['summary_metrics'].columns]
                print(self.analysis_results['summary_metrics'][available_cols].head())
            
            return True
            
        except Exception as e:
            print(f"ERROR in analysis: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def create_visualizations(self) -> bool:
        """
        Create all plots and visualizations.
        
        Returns:
            True if plotting completed successfully, False otherwise
        """
        print("\n" + "=" * 60)
        print("CREATING VISUALIZATIONS")
        print("=" * 60)
        
        try:
            plots_dir = Path(self.output_path) / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
            
            print("Generating task-specific learning curves...")
            print("Creating performance comparisons per task...")
            print("Building individual metric visualizations...")
            
            # Basic task-specific plots
            self.plot_files = create_task_specific_plots(
                self.analysis_results['learning_curves'],
                self.analysis_results['summary_metrics'],
                self.progress_data,
                str(plots_dir)
            )
            
            # Advanced statistical analysis plots
            print("Creating advanced statistical analyses...")
            advanced_plots = create_advanced_analysis_plots(
                self.analysis_results['learning_curves'],
                self.analysis_results['summary_metrics'],
                self.progress_data,
                self.monitor_data,
                str(plots_dir)
            )
            
            # Combine plot files
            self.plot_files.update(advanced_plots)
            
            print(f"\nPlots created:")
            for name, path in self.plot_files.items():
                print(f"  {name}: {Path(path).name}")
            
            return True
            
        except Exception as e:
            print(f"ERROR creating plots: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def export_results(self) -> bool:
        """
        Export all results to various formats.
        
        Returns:
            True if export completed successfully, False otherwise
        """
        print("\n" + "=" * 60)
        print("EXPORTING RESULTS")
        print("=" * 60)
        
        try:
            print("Saving CSV files...")
            print("Generating LaTeX tables...")
            print("Creating experiment report...")
            
            self.exported_files = export_all_results(
                self.analysis_results['learning_curves'],
                self.analysis_results['summary_metrics'],
                self.analysis_results['convergence'],
                self.progress_data,
                self.output_path
            )
            
            print(f"\nResults exported:")
            print(f"  Summary CSV: {Path(self.exported_files['summary_csv']).name}")
            print(f"  LaTeX tables: {len(self.exported_files['latex_tables'])} files")
            print(f"  Algorithm-specific: {len(self.exported_files['algorithm_specific'])} algorithms")
            print(f"  Experiment report: {Path(self.exported_files['experiment_report']).name}")
            
            return True
            
        except Exception as e:
            print(f"ERROR exporting results: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def create_final_summary(self):
        """Create a final summary of the analysis."""
        print("\n" + "=" * 60)
        print("ANALYSIS SUMMARY")
        print("=" * 60)
        
        # Performance summary
        summary_df = self.analysis_results['summary_metrics']
        
        print("\nTOP PERFORMING ALGORITHMS BY TASK:")
        print("-" * 40)
        
        for task in summary_df['task'].unique():
            task_data = summary_df[summary_df['task'] == task]
            best_final = task_data.loc[task_data['final_success_mean'].idxmax()]
            best_auc = task_data.loc[task_data['auc_score_mean'].idxmax()]
            
            print(f"\n{task}:")
            print(f"  Best final success: {best_final['algorithm']} ({best_final['final_success_mean']:.3f})")
            print(f"  Best AUC: {best_auc['algorithm']} ({best_auc['auc_score_mean']:.3f})")
        
        # File locations
        print(f"\nOUTPUT LOCATIONS:")
        print("-" * 20)
        print(f"Base directory: {self.output_path}")
        print(f"Plots: {self.output_path}/plots/")
        print(f"CSV files: {self.output_path}/csv/")
        print(f"LaTeX tables: {self.output_path}/latex/")
        print(f"Algorithm-specific: {self.output_path}/[algorithm]/")
        
        # Key files
        print(f"\nKEY FILES:")
        print("-" * 10)
        print(f"Summary CSV: {self.exported_files['summary_csv']}")
        print(f"Dashboard plot: {self.plot_files.get('dashboard', 'N/A')}")
        print(f"Experiment report: {self.exported_files['experiment_report']}")
        
        print(f"\nAnalysis completed successfully!")
        print(f"Total runtime: {time.time() - self.start_time:.1f} seconds")
    
    def run_complete_pipeline(self) -> bool:
        """
        Run the complete analysis pipeline.
        
        Returns:
            True if pipeline completed successfully, False otherwise
        """
        self.start_time = time.time()
        
        print("THESIS ANALYSIS PIPELINE")
        print("MSc Project: Surgical Subtask Automation using RL")
        print("Student: Klevis Filaj")
        print(f"Analysis started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Step 1: Load data
        if not self.load_data():
            return False
        
        # Step 2: Run analysis
        if not self.run_analysis():
            return False
        
        # Step 3: Create visualizations
        if not self.create_visualizations():
            return False
        
        # Step 4: Export results
        if not self.export_results():
            return False
        
        # Step 5: Create summary
        self.create_final_summary()
        
        return True


def load_config(config_path: Optional[str] = None) -> Dict:
    """
    Load configuration from file or return default config.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    default_config = {
        'logs_path': DEFAULT_LOGS_PATH,
        'output_path': DEFAULT_OUTPUT_PATH,
        'algorithms': ['ddpg', 'her_ddpg', 'her_sac', 'her_td3'],
        'tasks': None,  # All available tasks
        'max_steps': 1000000,  # 1M steps for AUC calculation
        'confidence_level': 0.95
    }
    
    if config_path and Path(config_path).exists():
        try:
            with open(config_path, 'r') as f:
                file_config = json.load(f)
            default_config.update(file_config)
            print(f"Loaded configuration from: {config_path}")
        except Exception as e:
            print(f"Error loading config file {config_path}: {e}")
            print("Using default configuration")
    
    return default_config


def main():
    """Main entry point for the analysis script."""
    parser = argparse.ArgumentParser(
        description="Thesis Analysis Pipeline for Surgical RL Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--logs-path', type=str, default='/home/klevisfilaj/thesis/logs',
                      help='Path to experiment logs directory')
    parser.add_argument('--output-path', type=str, default='/home/klevisfilaj/results',
                      help='Path for output results')
    parser.add_argument('--algorithms', type=str, default='ddpg,her_ddpg,her_sac,her_td3',
                      help='Comma-separated list of algorithms to analyze')
    parser.add_argument('--tasks', type=str, default=None,
                      help='Comma-separated list of tasks to analyze (default: all)')
    parser.add_argument('--max-steps', type=int, default=1000000,
                      help='Maximum environment steps for analysis')
    parser.add_argument('--config', type=str, default=None,
                      help='Path to configuration file')
    parser.add_argument('--quick', action='store_true',
                      help='Run quick analysis (reduced step limit)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override with command line arguments
    if args.logs_path != DEFAULT_LOGS_PATH:
        config['logs_path'] = args.logs_path
    if args.output_path != DEFAULT_OUTPUT_PATH:
        config['output_path'] = args.output_path
    if args.algorithms != 'ddpg,her_ddpg,her_sac,her_td3':
        config['algorithms'] = args.algorithms.split(',')
    if args.tasks:
        config['tasks'] = args.tasks.split(',')
    if args.max_steps != 1000000:
        config['max_steps'] = args.max_steps
    
    # Quick mode
    if args.quick:
        config['max_steps'] = 500000
        print("Quick mode: reduced max_steps to 500k")
    
    # Run the pipeline
    try:
        pipeline = ThesisAnalysisPipeline(config)
        success = pipeline.run_complete_pipeline()
        
        if success:
            print("\n✅ Analysis pipeline completed successfully!")
            sys.exit(0)
        else:
            print("\n❌ Analysis pipeline failed!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⚠️  Analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
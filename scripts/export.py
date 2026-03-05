"""
Export utilities for saving analysis results and generating LaTeX tables.

This module provides functions to export analysis results to CSV files,
generate LaTeX-ready tables, and organize outputs in a structured format.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import os
from pathlib import Path
import json


def _latex_escape(s):
    """Escape LaTeX special characters in strings."""
    rep = {
        '_': '\\_', '&': '\\&', '%': '\\%', '#': '\\#', '$': '\\$',
        '{': '\\{', '}': '\\}', '~': '\\textasciitilde{}', '^': '\\textasciicircum{}'
    }
    return ''.join(rep.get(ch, ch) for ch in str(s))


class ResultsExporter:
    """Class for exporting analysis results and generating LaTeX tables."""
    
    def __init__(self, base_output_dir: str = "/home/klevisfilaj/results"):
        """
        Initialize the exporter.
        
        Args:
            base_output_dir: Base directory for saving results
        """
        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_output_structure(self, algorithms: List[str], tasks: List[str]):
        """
        Create directory structure for organized output.
        
        Args:
            algorithms: List of algorithm names
            tasks: List of task names
        """
        # Create main directories
        (self.base_output_dir / "summary").mkdir(exist_ok=True)
        (self.base_output_dir / "plots").mkdir(exist_ok=True)
        (self.base_output_dir / "latex").mkdir(exist_ok=True)
        (self.base_output_dir / "csv").mkdir(exist_ok=True)
        
        # Create algorithm-specific directories
        for algo in algorithms:
            algo_dir = self.base_output_dir / algo
            algo_dir.mkdir(exist_ok=True)
            
            for task in tasks:
                task_dir = algo_dir / task
                task_dir.mkdir(exist_ok=True)
    
    def save_summary_csv(self, summary_df: pd.DataFrame, 
                        filename: str = "experiment_summary.csv") -> str:
        """
        Save summary metrics to CSV file.
        
        Args:
            summary_df: DataFrame with summary metrics
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_path = self.base_output_dir / "csv" / filename
        summary_df.to_csv(output_path, index=False)
        return str(output_path)
    
    def save_learning_curves_csv(self, learning_curves_df: pd.DataFrame,
                                filename: str = "learning_curves.csv") -> str:
        """
        Save learning curves data to CSV file.
        
        Args:
            learning_curves_df: DataFrame with learning curve data
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_path = self.base_output_dir / "csv" / filename
        learning_curves_df.to_csv(output_path, index=False)
        return str(output_path)
    
    def generate_latex_summary_table(self, summary_df: pd.DataFrame,
                                   metrics: List[str] = None,
                                   caption: str = "Experiment Results Summary",
                                   label: str = "tab:summary") -> str:
        """
        Generate LaTeX table from summary results.
        
        Args:
            summary_df: DataFrame with summary metrics
            metrics: List of metrics to include in table
            caption: Table caption
            label: Table label for referencing
            
        Returns:
            LaTeX table string
        """
        if metrics is None:
            metrics = ['final_success_mean', 'final_success_std', 
                      'auc_score_mean', 'auc_score_std',
                      'time_to_success_mean', 'time_to_success_std']
        
        # Filter metrics that exist in the DataFrame
        available_metrics = [m for m in metrics if m in summary_df.columns]
        
        # FIXED: Sort by algorithm and task for stable order
        summary_df = summary_df.sort_values(['algorithm', 'task'])
        
        # Create a formatted DataFrame for LaTeX
        latex_data = []
        
        for _, row in summary_df.iterrows():
            # FIXED: Escape algorithm and task names for LaTeX
            algo = _latex_escape(row['algorithm'])
            task = _latex_escape(row['task'])
            
            row_data = [algo, task]
            
            # FIXED: Combine mean and std into single columns for clarity
            i = 0
            while i < len(available_metrics):
                metric = available_metrics[i]
                
                if 'mean' in metric:
                    # Look for corresponding std metric
                    std_metric = metric.replace('_mean', '_std')
                    
                    mean_val = row[metric]
                    if std_metric in available_metrics and std_metric in row:
                        std_val = row[std_metric]
                    else:
                        std_val = np.nan
                    
                    # Format combined mean ± std
                    if pd.isna(mean_val):
                        formatted_value = "---"
                    elif pd.isna(std_val):
                        if 'success' in metric:
                            formatted_value = f"{mean_val:.3f}"
                        elif 'time' in metric:
                            formatted_value = f"{mean_val:.0f}" if mean_val < 10000 else f"{mean_val:.1e}"
                        else:
                            formatted_value = f"{mean_val:.3f}"
                    else:
                        if 'success' in metric:
                            formatted_value = f"{mean_val:.3f} $\\pm$ {std_val:.3f}"
                        elif 'time' in metric:
                            if mean_val < 10000:
                                formatted_value = f"{mean_val:.0f} $\\pm$ {std_val:.0f}"
                            else:
                                formatted_value = f"{mean_val:.1e} $\\pm$ {std_val:.1e}"
                        else:
                            formatted_value = f"{mean_val:.3f} $\\pm$ {std_val:.3f}"
                    
                    row_data.append(formatted_value)
                elif 'std' in metric:
                    # Skip std metrics as they're combined with mean
                    pass
                else:
                    # Handle other metrics normally
                    value = row[metric]
                    if pd.isna(value):
                        formatted_value = "---"
                    else:
                        formatted_value = f"{value:.3f}"
                    row_data.append(formatted_value)
                
                i += 1
            
            latex_data.append(row_data)
        
        # Create column headers with clearer labels
        headers = ['Algorithm', 'Task']
        for metric in available_metrics:
            if 'final_success_mean' in metric:
                headers.append('Final Success ($\\pm$)')
            elif 'final_success_std' in metric:
                continue  # Skip std columns as they're indicated in the mean header
            elif 'auc_score_mean' in metric:
                headers.append('AUC ($\\pm$)')
            elif 'auc_score_std' in metric:
                continue  # Skip std columns
            elif 'time_to_success_mean' in metric:
                headers.append('Time to 80\\% ($\\pm$)')
            elif 'time_to_success_std' in metric:
                continue  # Skip std columns
            else:
                headers.append(metric.replace('_', ' ').title())
        
        # Generate LaTeX table
        n_cols = len(headers)
        col_spec = '|l|l|' + 'c|' * (n_cols - 2)
        
        latex_table = f"""\\begin{{table}}[h]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\begin{{tabular}}{{{col_spec}}}
\\hline
"""
        
        # Add header
        latex_table += " & ".join(headers) + " \\\\\n\\hline\n"
        
        # Add data rows
        current_algo = None
        for i, row_data in enumerate(latex_data):
            if row_data[0] != current_algo:
                if current_algo is not None:
                    latex_table += "\\hline\n"
                current_algo = row_data[0]
            
            latex_table += " & ".join(str(x) for x in row_data) + " \\\\\n"
        
        latex_table += """\\hline
\\end{tabular}
\\end{table}
"""
        
        return latex_table
    
    def generate_latex_comparison_table(self, summary_df: pd.DataFrame,
                                      metric: str = 'final_success_mean',
                                      error_metric: str = 'final_success_std',
                                      caption: str = "Algorithm Comparison",
                                      label: str = "tab:comparison") -> str:
        """
        Generate LaTeX table comparing algorithms across tasks.
        
        Args:
            summary_df: DataFrame with summary metrics
            metric: Main metric to compare
            error_metric: Error metric for uncertainty
            caption: Table caption
            label: Table label
            
        Returns:
            LaTeX table string
        """
        # Pivot the data
        pivot_df = summary_df.pivot(index='task', columns='algorithm', values=metric)
        error_df = summary_df.pivot(index='task', columns='algorithm', values=error_metric)
        
        # FIXED: Sort algorithms for stable column order
        pivot_df = pivot_df.reindex(columns=sorted(pivot_df.columns))
        error_df = error_df.reindex(columns=sorted(error_df.columns))
        
        # Create LaTeX table
        # FIXED: Escape algorithm and task names for LaTeX
        algorithms = [_latex_escape(algo) for algo in pivot_df.columns.tolist()]
        tasks = [_latex_escape(task) for task in pivot_df.index.tolist()]
        
        col_spec = '|l|' + 'c|' * len(algorithms)
        
        latex_table = f"""\\begin{{table}}[h]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\begin{{tabular}}{{{col_spec}}}
\\hline
Task & """ + " & ".join(algorithms) + """ \\\\
\\hline
"""
        
        for i, task in enumerate(tasks):
            original_task = pivot_df.index.tolist()[i]  # Keep original for data lookup
            row_data = [task]
            
            for j, algo in enumerate(algorithms):
                original_algo = pivot_df.columns.tolist()[j]  # Keep original for data lookup
                mean_val = pivot_df.loc[original_task, original_algo]
                # FIXED: Use original_algo instead of escaped algo for column lookup
                std_val = error_df.loc[original_task, original_algo] if original_algo in error_df.columns else np.nan
                
                if pd.isna(mean_val):
                    formatted_val = "---"
                else:
                    if pd.isna(std_val):
                        if 'success' in metric:
                            formatted_val = f"{mean_val:.3f}"
                        else:
                            formatted_val = f"{mean_val:.2f}"
                    else:
                        # IMPROVED: Use "mean ± std" format in single cell
                        if 'success' in metric:
                            formatted_val = f"{mean_val:.3f} $\\pm$ {std_val:.3f}"
                        elif 'time' in metric and mean_val >= 10000:
                            formatted_val = f"{mean_val:.1e} $\\pm$ {std_val:.1e}"
                        else:
                            formatted_val = f"{mean_val:.2f} $\\pm$ {std_val:.2f}"
                
                row_data.append(formatted_val)
            
            latex_table += " & ".join(row_data) + " \\\\\n"
        
        latex_table += """\\hline
\\end{tabular}
\\end{table}
"""
        
        return latex_table
    
    def save_latex_tables(self, summary_df: pd.DataFrame,
                         output_dir: Optional[str] = None) -> Dict[str, str]:
        """
        Generate and save multiple LaTeX tables.
        
        Args:
            summary_df: DataFrame with summary metrics
            output_dir: Output directory (default: base_output_dir/latex)
            
        Returns:
            Dictionary mapping table names to file paths
        """
        if output_dir is None:
            output_dir = self.base_output_dir / "latex"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        table_files = {}
        
        # Summary table with all metrics
        summary_table = self.generate_latex_summary_table(
            summary_df,
            caption="Comprehensive Experiment Results",
            label="tab:comprehensive_results"
        )
        
        summary_path = output_dir / "comprehensive_results.tex"
        with open(summary_path, 'w') as f:
            f.write(summary_table)
        table_files['comprehensive'] = str(summary_path)
        
        # Final success comparison
        success_table = self.generate_latex_comparison_table(
            summary_df,
            metric='final_success_mean',
            error_metric='final_success_std',
            caption="Final Success Rate Comparison",
            label="tab:final_success"
        )
        
        success_path = output_dir / "final_success_comparison.tex"
        with open(success_path, 'w') as f:
            f.write(success_table)
        table_files['final_success'] = str(success_path)
        
        # AUC comparison
        auc_table = self.generate_latex_comparison_table(
            summary_df,
            metric='auc_score_mean',
            error_metric='auc_score_std',
            caption="Area Under Curve (AUC) Comparison",
            label="tab:auc_comparison"
        )
        
        auc_path = output_dir / "auc_comparison.tex"
        with open(auc_path, 'w') as f:
            f.write(auc_table)
        table_files['auc'] = str(auc_path)
        
        # Time to success comparison (only for algorithms that reached threshold)
        time_data = summary_df[~summary_df['time_to_success_mean'].isna()]
        if not time_data.empty:
            time_table = self.generate_latex_comparison_table(
                time_data,
                metric='time_to_success_mean',
                error_metric='time_to_success_std',
                caption="Time to 80\\% Success Rate (Environment Steps)",
                label="tab:time_to_success"
            )
            
            time_path = output_dir / "time_to_success.tex"
            with open(time_path, 'w') as f:
                f.write(time_table)
            table_files['time_to_success'] = str(time_path)
        
        return table_files
    
    def export_algorithm_specific_results(self, progress_df: pd.DataFrame,
                                        summary_df: pd.DataFrame,
                                        algorithm: str) -> Dict[str, str]:
        """
        Export detailed results for a specific algorithm.
        
        Args:
            progress_df: DataFrame with progress data
            summary_df: DataFrame with summary metrics
            algorithm: Algorithm name
            
        Returns:
            Dictionary mapping export types to file paths
        """
        algo_dir = self.base_output_dir / algorithm
        algo_dir.mkdir(exist_ok=True)
        
        exported_files = {}
        
        # Filter data for this algorithm
        algo_progress = progress_df[progress_df['algorithm'] == algorithm]
        algo_summary = summary_df[summary_df['algorithm'] == algorithm]
        
        # Save detailed progress data
        progress_path = algo_dir / f"{algorithm}_progress.csv"
        algo_progress.to_csv(progress_path, index=False)
        exported_files['progress'] = str(progress_path)
        
        # Save summary for this algorithm
        summary_path = algo_dir / f"{algorithm}_summary.csv"
        algo_summary.to_csv(summary_path, index=False)
        exported_files['summary'] = str(summary_path)
        
        # Generate algorithm-specific LaTeX table
        if not algo_summary.empty:
            algo_table = self.generate_latex_summary_table(
                algo_summary,
                caption=f"{algorithm.upper()} Detailed Results",
                label=f"tab:{algorithm}_results"
            )
            
            latex_path = algo_dir / f"{algorithm}_table.tex"
            with open(latex_path, 'w') as f:
                f.write(algo_table)
            exported_files['latex'] = str(latex_path)
        
        return exported_files
    
    def create_experiment_report(self, summary_df: pd.DataFrame,
                               convergence_df: pd.DataFrame,
                               metadata: Dict,
                               filename: str = "experiment_report.json") -> str:
        """
        Create a comprehensive experiment report in JSON format.
        
        Args:
            summary_df: DataFrame with summary metrics
            convergence_df: DataFrame with convergence analysis
            metadata: Dictionary with experiment metadata
            filename: Output filename
            
        Returns:
            Path to saved report
        """
        report = {
            "experiment_metadata": metadata,
            "summary_statistics": {
                "algorithms_tested": summary_df['algorithm'].unique().tolist(),
                "tasks_tested": summary_df['task'].unique().tolist(),
                "total_experiments": len(summary_df),
                "seeds_per_main_task": 5,
                "seeds_per_other_task": 1
            },
            "performance_summary": {},
            "convergence_analysis": {},
            "key_findings": []
        }
        
        # Add performance summary
        for _, row in summary_df.iterrows():
            algo = row['algorithm']
            task = row['task']
            
            if algo not in report["performance_summary"]:
                report["performance_summary"][algo] = {}
            
            report["performance_summary"][algo][task] = {
                "final_success_rate": {
                    "mean": float(row['final_success_mean']) if not pd.isna(row['final_success_mean']) else None,
                    "std": float(row['final_success_std']) if not pd.isna(row['final_success_std']) else None
                },
                "auc_score": {
                    "mean": float(row['auc_score_mean']) if not pd.isna(row['auc_score_mean']) else None,
                    "std": float(row['auc_score_std']) if not pd.isna(row['auc_score_std']) else None
                },
                "time_to_80_percent": {
                    "mean": float(row['time_to_success_mean']) if not pd.isna(row['time_to_success_mean']) else None,
                    "std": float(row['time_to_success_std']) if not pd.isna(row['time_to_success_std']) else None
                },
                "n_seeds": int(row['n_seeds'])
            }
        
        # Add convergence analysis
        if not convergence_df.empty:
            for _, row in convergence_df.iterrows():
                algo = row['algorithm']
                task = row['task']
                
                if algo not in report["convergence_analysis"]:
                    report["convergence_analysis"][algo] = {}
                
                report["convergence_analysis"][algo][task] = {
                    "final_variance": float(row['final_variance_mean']) if not pd.isna(row['final_variance_mean']) else None,
                    "overall_slope": float(row['overall_slope_mean']) if not pd.isna(row['overall_slope_mean']) else None
                }
        
        # Save report
        report_path = self.base_output_dir / "summary" / filename
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        return str(report_path)


def export_all_results(learning_curves_df: pd.DataFrame,
                      summary_df: pd.DataFrame,
                      convergence_df: pd.DataFrame,
                      progress_df: pd.DataFrame,
                      output_dir: str = "/home/klevisfilaj/results") -> Dict[str, Union[str, Dict]]:
    """
    Export all analysis results in various formats.
    
    Args:
        learning_curves_df: DataFrame with learning curve data
        summary_df: DataFrame with summary metrics  
        convergence_df: DataFrame with convergence analysis
        progress_df: DataFrame with raw progress data
        output_dir: Base output directory
        
    Returns:
        Dictionary with paths to all exported files
    """
    exporter = ResultsExporter(output_dir)
    
    # Create directory structure
    algorithms = summary_df['algorithm'].unique().tolist()
    tasks = summary_df['task'].unique().tolist()
    exporter.create_output_structure(algorithms, tasks)
    
    exported_files = {}
    
    # Save CSV files
    exported_files['summary_csv'] = exporter.save_summary_csv(summary_df)
    exported_files['learning_curves_csv'] = exporter.save_learning_curves_csv(learning_curves_df)
    
    # Generate LaTeX tables
    exported_files['latex_tables'] = exporter.save_latex_tables(summary_df)
    
    # Export algorithm-specific results
    exported_files['algorithm_specific'] = {}
    for algo in algorithms:
        exported_files['algorithm_specific'][algo] = exporter.export_algorithm_specific_results(
            progress_df, summary_df, algo
        )
    
    # Create experiment report
    metadata = {
        "analysis_date": pd.Timestamp.now().isoformat(),
        "algorithms": algorithms,
        "tasks": tasks,
        "main_tasks": ['ECMReach-v0', 'NeedleReach-v0'],
        "analysis_version": "1.0"
    }
    
    exported_files['experiment_report'] = exporter.create_experiment_report(
        summary_df, convergence_df, metadata
    )
    
    return exported_files


if __name__ == "__main__":
    # Example usage
    from data_loading import load_experiment_data
    from analysis import analyze_experiments
    
    print("Loading data and running analysis...")
    progress_data, monitor_data = load_experiment_data()
    
    if not progress_data.empty:
        results = analyze_experiments(progress_data, monitor_data)
        
        print("Exporting results...")
        exported = export_all_results(
            results['learning_curves'],
            results['summary_metrics'],
            results['convergence'],
            progress_data
        )
        
        print("Files exported:")
        print(f"  Summary CSV: {exported['summary_csv']}")
        print(f"  LaTeX tables: {list(exported['latex_tables'].keys())}")
        print(f"  Experiment report: {exported['experiment_report']}")
    else:
        print("No data available for export.")
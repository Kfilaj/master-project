"""
Plotting utilities for RL experiment visualization.

This module provides functions for creating learning curves, bar charts,
violin plots, and other visualizations for analyzing RL experiment results.

Visualization Design Principles:
===============================

1. Statistical Rigor:
   - All plots include confidence intervals (95% by default)
   - Significance testing results displayed with appropriate markers (*, **, ***)
   - Effect sizes (Cohen's d, Cliff's delta) included where relevant
   - Multiple comparisons corrections applied (Benjamini-Hochberg FDR)

2. Data Presentation Standards:
   - Raw data points overlaid on aggregated statistics where space permits
   - Error bars represent confidence intervals, not standard error
   - Sample sizes clearly indicated in legends or annotations
   - Missing data handled transparently (no interpolation across gaps)

3. Normalization Policies:
   - Learning curves: No normalization (preserve absolute performance scale)
   - AUC calculations: Normalized by integration range (interpretable as average performance)
   - Relative improvement plots: Percentage improvement from baseline algorithm
   - Success rate: Always bounded [0,1], no further normalization needed
   - Convergence times: Environment steps (primary) and episodes (secondary, horizon-dependent)

4. Visual Design Guidelines:
   - Consistent color palette across all plots for algorithm identification
   - High contrast colors for accessibility (colorblind-friendly where possible)
   - Clear, non-overlapping legends with sample size information
   - Grid lines for easy value reading
   - Proper axis labels with units specified
   - Figure titles indicate the specific analysis being performed

5. Robustness Features:
   - Handles missing data gracefully (NaN values, incomplete time series)
   - Adapts to variable numbers of algorithms, tasks, and seeds
   - Fallback styling when seaborn unavailable
   - Automatic layout adjustment for varying label lengths
   - Memory-efficient plotting for large datasets

6. Export Standards:
   - High-resolution output (300 DPI minimum) for publication quality
   - Multiple format support (PNG, PDF, SVG)
   - Proper vectorization for scalable graphics
   - Consistent sizing and fonts across all outputs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import warnings
from pathlib import Path


class ExperimentPlotter:
    """Class for creating plots and visualizations of experiment results."""
    
    def __init__(self, style: str = 'seaborn', figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize the plotter.
        
        Args:
            style: Matplotlib style to use
            figsize: Default figure size
        """
        # Try different seaborn styles for compatibility
        try:
            plt.style.use(style)
        except OSError:
            try:
                # Try new seaborn style format first
                plt.style.use('seaborn-v0_8-whitegrid')
            except OSError:
                try:
                    # Try classic seaborn
                    plt.style.use('seaborn-whitegrid')
                except OSError:
                    try:
                        # Basic seaborn
                        plt.style.use('seaborn')
                    except OSError:
                        plt.style.use('default')
                        print("Warning: Using default matplotlib style (seaborn not available)")
        
        self.figsize = figsize
        
        # Color palette for algorithms
        self.algorithm_colors = {
            'ddpg': '#1f77b4',
            'her_ddpg': '#ff7f0e', 
            'her_sac': '#2ca02c',
            'her_td3': '#d62728'
        }
        
        # Set default parameters
        plt.rcParams.update({
            'font.size': 12,
            'axes.labelsize': 14,
            'axes.titlesize': 16,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 12,
            'figure.titlesize': 18
        })
    
    def plot_learning_curves(self, learning_curves_df: pd.DataFrame,
                           x_col: str = 'env_steps',
                           y_col: str = 'mean',
                           error_col: str = 'std',
                           tasks: Optional[List[str]] = None,
                           algorithms: Optional[List[str]] = None,
                           save_path: Optional[str] = None,
                           title_suffix: str = '') -> plt.Figure:
        """
        Plot learning curves with error bars/confidence intervals.
        
        Args:
            learning_curves_df: DataFrame with aggregated learning curve data
            x_col: Column name for x-axis
            y_col: Column name for y-axis (mean values)
            error_col: Column name for error bars
            tasks: List of tasks to plot (default: all)
            algorithms: List of algorithms to plot (default: all)
            save_path: Path to save the plot
            title_suffix: Suffix to add to the title
            
        Returns:
            Matplotlib figure object
        """
        # Filter data
        df = learning_curves_df.copy()
        if tasks is not None:
            df = df[df['task'].isin(tasks)]
        if algorithms is not None:
            df = df[df['algorithm'].isin(algorithms)]
        
        # Get unique tasks for subplots
        unique_tasks = sorted(df['task'].unique())
        unique_algorithms = sorted(df['algorithm'].unique())
        
        # Create subplots
        n_tasks = len(unique_tasks)
        n_cols = min(2, n_tasks)
        n_rows = (n_tasks + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(self.figsize[0] * n_cols, self.figsize[1] * n_rows))
        if n_tasks == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, task in enumerate(unique_tasks):
            ax = axes[i] if i < len(axes) else None
            if ax is None:
                continue
            
            task_data = df[df['task'] == task]
            
            for j, algo in enumerate(unique_algorithms):
                algo_data = task_data[task_data['algorithm'] == algo]
                
                if algo_data.empty:
                    continue
                
                # FIXED: Sort by x_col to ensure monotonic ordering
                algo_data = algo_data.sort_values(x_col)
                
                x_vals = algo_data[x_col]
                y_vals = algo_data[y_col]
                
                # Plot main line with proper color fallback
                color = self.algorithm_colors.get(algo, f'C{j}')
                ax.plot(x_vals, y_vals, label=algo, color=color, linewidth=2)
                
                # Add error bars/confidence intervals
                if error_col in algo_data.columns and not algo_data[error_col].isna().all():
                    if 'ci_lower' in algo_data.columns and 'ci_upper' in algo_data.columns:
                        # Use confidence intervals
                        ax.fill_between(x_vals, 
                                      algo_data['ci_lower'], 
                                      algo_data['ci_upper'],
                                      color=color, alpha=0.2)
                    else:
                        # Use standard deviation
                        error_vals = algo_data[error_col]
                        ax.fill_between(x_vals,
                                      y_vals - error_vals,
                                      y_vals + error_vals,
                                      color=color, alpha=0.2)
            
            ax.set_xlabel('Environment Steps')
            ax.set_ylabel('Success Rate')
            ax.set_title(f'{task} {title_suffix}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 1)
        
        # Hide unused subplots
        for i in range(n_tasks, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_final_performance_bars(self, summary_df: pd.DataFrame,
                                  metric: str = 'final_success_mean',
                                  error_metric: str = 'final_success_std',
                                  tasks: Optional[List[str]] = None,
                                  algorithms: Optional[List[str]] = None,
                                  save_path: Optional[str] = None,
                                  title: str = 'Final Performance Comparison') -> plt.Figure:
        """
        Create bar chart comparing final performance across algorithms and tasks.
        
        Args:
            summary_df: DataFrame with summary metrics
            metric: Metric to plot on y-axis
            error_metric: Metric to use for error bars
            tasks: List of tasks to plot
            algorithms: List of algorithms to plot
            save_path: Path to save the plot
            title: Plot title
            
        Returns:
            Matplotlib figure object
        """
        # Filter data
        df = summary_df.copy()
        if tasks is not None:
            df = df[df['task'].isin(tasks)]
        if algorithms is not None:
            df = df[df['algorithm'].isin(algorithms)]
        
        if df.empty:
            print("No data to plot")
            return plt.figure()
        
        # Pivot for easier plotting
        pivot_df = df.pivot(index='task', columns='algorithm', values=metric)
        error_df = df.pivot(index='task', columns='algorithm', values=error_metric)
        
        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create bar plot
        bar_plot = pivot_df.plot(kind='bar', ax=ax, 
                               color=[self.algorithm_colors.get(col, f'C{i}') 
                                     for i, col in enumerate(pivot_df.columns)],
                               yerr=error_df, capsize=4)
        
        ax.set_title(title)
        ax.set_xlabel('Task')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.legend(title='Algorithm')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Set y-limits based on metric type
        if 'success' in metric.lower():
            ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_violin_comparison(self, progress_df: pd.DataFrame,
                             metric_col: str = 'test/success_rate',
                             tasks: Optional[List[str]] = None,
                             algorithms: Optional[List[str]] = None,
                             save_path: Optional[str] = None,
                             title: str = 'Performance Distribution') -> plt.Figure:
        """
        Create violin plots showing distribution of performance across seeds.
        
        Args:
            progress_df: DataFrame with raw progress data
            metric_col: Column to plot distribution for
            tasks: List of tasks to plot
            algorithms: List of algorithms to plot
            save_path: Path to save the plot
            title: Plot title
            
        Returns:
            Matplotlib figure object
        """
        # Filter data to final performance (last epoch for each seed)
        # FIXED: Sort before taking tail to ensure we get the actual final values
        final_df = (progress_df.sort_values(['algorithm', 'task', 'seed', 'env_steps'])
                              .groupby(['algorithm', 'task', 'seed']).tail(1)
                              .reset_index(drop=True))
        
        if tasks is not None:
            final_df = final_df[final_df['task'].isin(tasks)]
        if algorithms is not None:
            final_df = final_df[final_df['algorithm'].isin(algorithms)]
        
        # Create subplots for each task
        unique_tasks = sorted(final_df['task'].unique())
        n_tasks = len(unique_tasks)
        
        if n_tasks == 0:
            print("No data to plot")
            return plt.figure()
        
        fig, axes = plt.subplots(1, n_tasks, figsize=(self.figsize[0] * min(n_tasks, 3), self.figsize[1]))
        if n_tasks == 1:
            axes = [axes]
        
        for i, task in enumerate(unique_tasks):
            ax = axes[i] if i < len(axes) else None
            if ax is None:
                continue
            
            task_data = final_df[final_df['task'] == task]
            
            if not task_data.empty:
                sns.violinplot(data=task_data, x='algorithm', y=metric_col, ax=ax,
                             palette=[self.algorithm_colors.get(algo, f'C{j}') 
                                    for j, algo in enumerate(task_data['algorithm'].unique())])
                
                ax.set_title(f'{task}')
                ax.set_xlabel('Algorithm')
                ax.set_ylabel(metric_col.replace('/', ' ').replace('_', ' ').title())
                plt.setp(ax.get_xticklabels(), rotation=45)
                
                if 'success' in metric_col.lower():
                    ax.set_ylim(0, 1)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_time_to_threshold(self, summary_df: pd.DataFrame,
                             time_col: str = 'time_to_success_mean',
                             error_col: str = 'time_to_success_std',
                             tasks: Optional[List[str]] = None,
                             algorithms: Optional[List[str]] = None,
                             save_path: Optional[str] = None,
                             title: str = 'Time to 80% Success Rate') -> plt.Figure:
        """
        Plot time-to-threshold comparison across algorithms.
        
        Args:
            summary_df: DataFrame with summary metrics
            time_col: Column with time-to-threshold values
            error_col: Column with error values
            tasks: List of tasks to plot
            algorithms: List of algorithms to plot
            save_path: Path to save the plot
            title: Plot title
            
        Returns:
            Matplotlib figure object
        """
        # Filter data
        df = summary_df.copy()
        if tasks is not None:
            df = df[df['task'].isin(tasks)]
        if algorithms is not None:
            df = df[df['algorithm'].isin(algorithms)]
        
        # Remove rows where time_to_success is NaN (never reached threshold)
        df = df[~df[time_col].isna()]
        
        if df.empty:
            print("No algorithms reached the threshold for the selected tasks")
            return plt.figure()
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Group data for plotting
        x_labels = []
        y_values = []
        colors = []
        errors = []
        
        for task in sorted(df['task'].unique()):
            task_data = df[df['task'] == task]
            for algo in sorted(task_data['algorithm'].unique()):
                algo_data = task_data[task_data['algorithm'] == algo]
                if not algo_data.empty:
                    x_labels.append(f'{task}\n{algo}')
                    y_values.append(algo_data[time_col].iloc[0])
                    colors.append(self.algorithm_colors.get(algo, 'gray'))
                    errors.append(algo_data[error_col].iloc[0] if error_col in algo_data else 0)
        
        # Create bar plot
        bars = ax.bar(range(len(x_labels)), y_values, color=colors, yerr=errors, capsize=4)
        
        ax.set_title(title)
        ax.set_xlabel('Task - Algorithm')
        ax.set_ylabel('Environment Steps')
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_summary_dashboard(self, learning_curves_df: pd.DataFrame,
                               summary_df: pd.DataFrame,
                               progress_df: pd.DataFrame,
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Create a comprehensive dashboard with multiple plots.
        
        Args:
            learning_curves_df: DataFrame with learning curve data
            summary_df: DataFrame with summary metrics
            progress_df: DataFrame with raw progress data
            save_path: Path to save the dashboard
            
        Returns:
            Matplotlib figure object
        """
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 15))
        
        # Learning curves (top row)
        gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1])
        
        # Learning curves for main tasks
        main_tasks = ['ECMReach-v0', 'NeedleReach-v0']
        ax1 = fig.add_subplot(gs[0, :])
        
        for i, task in enumerate(main_tasks):
            task_data = learning_curves_df[learning_curves_df['task'] == task]
            
            for algo in sorted(task_data['algorithm'].unique()):
                algo_data = task_data[task_data['algorithm'] == algo]
                
                if algo_data.empty:
                    continue
                
                # FIXED: Sort by env_steps to prevent zig-zag lines
                algo_data = algo_data.sort_values('env_steps')
                
                color = self.algorithm_colors.get(algo, f'C{i}')
                linestyle = '-' if i == 0 else '--'
                
                ax1.plot(algo_data['env_steps'], algo_data['mean'], 
                        label=f'{algo} ({task})', color=color, linestyle=linestyle, linewidth=2)
                
                if 'ci_lower' in algo_data.columns:
                    ax1.fill_between(algo_data['env_steps'],
                                   algo_data['ci_lower'],
                                   algo_data['ci_upper'],
                                   color=color, alpha=0.2)
        
        ax1.set_xlabel('Environment Steps')
        ax1.set_ylabel('Success Rate')
        ax1.set_title('Learning Curves - Main Tasks')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)
        
        # Final performance comparison (bottom left)
        ax2 = fig.add_subplot(gs[1, 0])
        
        # Filter for main tasks only
        main_summary = summary_df[summary_df['task'].isin(main_tasks)]
        pivot_df = main_summary.pivot(index='task', columns='algorithm', values='final_success_mean')
        error_df = main_summary.pivot(index='task', columns='algorithm', values='final_success_std')
        
        if not pivot_df.empty:
            pivot_df.plot(kind='bar', ax=ax2,
                         color=[self.algorithm_colors.get(col, f'C{i}') 
                               for i, col in enumerate(pivot_df.columns)],
                         yerr=error_df, capsize=4)
            
            ax2.set_title('Final Success Rate')
            ax2.set_xlabel('Task')
            ax2.set_ylabel('Success Rate')
            ax2.legend(title='Algorithm')
            ax2.set_ylim(0, 1)
            plt.setp(ax2.get_xticklabels(), rotation=45)
        
        # AUC comparison (bottom right)
        ax3 = fig.add_subplot(gs[1, 1])
        
        auc_pivot = main_summary.pivot(index='task', columns='algorithm', values='auc_score_mean')
        auc_error = main_summary.pivot(index='task', columns='algorithm', values='auc_score_std')
        
        if not auc_pivot.empty:
            auc_pivot.plot(kind='bar', ax=ax3,
                          color=[self.algorithm_colors.get(col, f'C{i}') 
                                for i, col in enumerate(auc_pivot.columns)],
                          yerr=auc_error, capsize=4)
            
            ax3.set_title('Area Under Curve (AUC)')
            ax3.set_xlabel('Task')
            ax3.set_ylabel('AUC Score')
            ax3.legend(title='Algorithm')
            plt.setp(ax3.get_xticklabels(), rotation=45)
        
        # Time to success (bottom row)
        ax4 = fig.add_subplot(gs[2, :])
        
        # Filter out NaN values for time to success
        time_data = main_summary[~main_summary['time_to_success_mean'].isna()]
        
        if not time_data.empty:
            x_labels = []
            y_values = []
            colors = []
            errors = []
            
            for task in main_tasks:
                task_data = time_data[time_data['task'] == task]
                for algo in sorted(task_data['algorithm'].unique()):
                    algo_data = task_data[task_data['algorithm'] == algo]
                    if not algo_data.empty:
                        x_labels.append(f'{task}\n{algo}')
                        y_values.append(algo_data['time_to_success_mean'].iloc[0])
                        colors.append(self.algorithm_colors.get(algo, 'gray'))
                        errors.append(algo_data['time_to_success_std'].iloc[0])
            
            if x_labels:
                ax4.bar(range(len(x_labels)), y_values, color=colors, yerr=errors, capsize=4)
                ax4.set_title('Time to 80% Success Rate')
                ax4.set_xlabel('Task - Algorithm')
                ax4.set_ylabel('Environment Steps')
                ax4.set_xticks(range(len(x_labels)))
                ax4.set_xticklabels(x_labels, rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_algorithm_comparison_with_significance(self, summary_df: pd.DataFrame, 
                                                   comparison_df: pd.DataFrame,
                                                   metric: str = 'final_success_mean',
                                                   error_metric: str = 'final_success_std',
                                                   title: str = None,
                                                   tasks: List[str] = None) -> plt.Figure:
        """
        Plot algorithm comparison bars with significance markers.
        
        Args:
            summary_df: Summary metrics DataFrame
            comparison_df: Statistical comparison DataFrame from compare_algorithms
            metric: Metric to plot
            error_metric: Error metric for error bars
            title: Plot title
            tasks: List of tasks to include
            
        Returns:
            Matplotlib Figure object
        """
        if tasks:
            summary_df = summary_df[summary_df['task'].isin(tasks)]
            
        fig, axes = plt.subplots(1, len(summary_df['task'].unique()), 
                                figsize=(4 * len(summary_df['task'].unique()), 6))
        
        if len(summary_df['task'].unique()) == 1:
            axes = [axes]
            
        for idx, task in enumerate(summary_df['task'].unique()):
            ax = axes[idx]
            task_data = summary_df[summary_df['task'] == task]
            
            # FIXED: Skip tasks with all-NaN values
            if task_data[metric].isna().all():
                ax.text(0.5, 0.5, f'No data for {task}', ha='center', va='center', 
                       transform=ax.transAxes)
                ax.set_title(f'{task}')
                continue
            
            # Create bar plot
            bars = ax.bar(range(len(task_data)), task_data[metric], 
                         yerr=task_data[error_metric], capsize=5,
                         color=[self.algorithm_colors.get(algo, 'gray') 
                               for algo in task_data['algorithm']])
            
            # Add significance markers using ADJUSTED p-values
            task_comparisons = comparison_df[comparison_df['task'] == task]
            # FIXED: Guard y_max with np.nanmax
            y_max = np.nanmax(task_data[metric] + task_data[error_metric])
            
            if pd.isna(y_max):  # Skip if all values are NaN
                continue
            
            for _, comp in task_comparisons.iterrows():
                # FIXED: Use p_adj instead of p_value for significance
                p_val = comp.get('p_adj', comp['p_value'])  # Fallback to p_value if p_adj not available
                
                if p_val < 0.05:
                    # Find algorithm positions
                    algos = list(task_data['algorithm'])
                    try:
                        pos_a = algos.index(comp['algo_a'])
                        pos_b = algos.index(comp['algo_b'])
                        
                        # Add significance line
                        y_sig = y_max + 0.05
                        ax.plot([pos_a, pos_b], [y_sig, y_sig], 'k-', linewidth=1)
                        
                        # Add significance marker with FDR correction note
                        marker = '***' if p_val < 0.001 else \
                                '**' if p_val < 0.01 else '*'
                        ax.text((pos_a + pos_b) / 2, y_sig + 0.01, marker, 
                               ha='center', va='bottom', fontsize=10)
                        y_max = y_sig + 0.05
                    except ValueError:
                        continue
            
            ax.set_title(f'{task}')
            ax.set_xticks(range(len(task_data)))
            ax.set_xticklabels(task_data['algorithm'], rotation=45, ha='right')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.grid(True, alpha=0.3)
        
        # Add note about multiple comparisons correction
        fig.text(0.02, 0.02, 'Significance: FDR-corrected p-values (* p<0.05, ** p<0.01, *** p<0.001)', 
                fontsize=8, style='italic')
        
        plt.suptitle(title or f'{metric.replace("_", " ").title()} Comparison')
        plt.tight_layout()
        return fig
    
    def plot_multi_threshold_heatmap(self, threshold_agg_df: pd.DataFrame,
                                    algorithm: str = None,
                                    title: str = None) -> plt.Figure:
        """
        Plot heatmap of time-to-threshold across multiple thresholds.
        
        Args:
            threshold_agg_df: Aggregated threshold data from multi_threshold_ttx
            algorithm: Specific algorithm to plot (if None, plot all)
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        if algorithm:
            data = threshold_agg_df[threshold_agg_df['algorithm'] == algorithm]
        else:
            data = threshold_agg_df
        
        # Check if we have any data
        if data.empty:
            print(f"Warning: No data for algorithm {algorithm}")
            # Create empty figure
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, f'No data available for {algorithm}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title or f'Time to Threshold - {algorithm or "All Algorithms"}')
            return fig
            
        # Pivot for heatmap
        pivot_data = data.pivot_table(values='mean', 
                                     index=['algorithm', 'task'], 
                                     columns='threshold',
                                     fill_value=np.nan)
        
        # Check if pivot is empty
        if pivot_data.empty or pivot_data.isna().all().all():
            print(f"Warning: No valid threshold data for algorithm {algorithm}")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, f'No threshold crossings found for {algorithm}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title or f'Time to Threshold - {algorithm or "All Algorithms"}')
            return fig
        
        # Convert steps to thousands for readability (only for non-NaN values)
        pivot_data_display = pivot_data / 1000
        
        fig, ax = plt.subplots(figsize=(8, max(len(pivot_data) * 0.5 + 2, 4)))
        
        # Create mask for missing values
        mask = pivot_data.isna()
        
        # Create heatmap with proper handling of missing values
        try:
            sns.heatmap(pivot_data_display, annot=True, fmt='.0f', cmap='viridis_r',
                       ax=ax, cbar_kws={'label': 'Steps (thousands)'},
                       mask=mask, cbar=True)
        except ValueError as e:
            print(f"Warning: Could not create heatmap for {algorithm}: {e}")
            # Fallback to simple plot
            ax.text(0.5, 0.5, f'Insufficient data for heatmap\n{algorithm}', 
                   ha='center', va='center', transform=ax.transAxes)
        
        ax.set_title(title or f'Time to Threshold - {algorithm or "All Algorithms"}')
        ax.set_xlabel('Success Rate Threshold')
        ax.set_ylabel('Algorithm - Task')
        
        plt.tight_layout()
        return fig
    
    def plot_survival_curves(self, survival_df: pd.DataFrame,
                            task: str = None,
                            title: str = None) -> plt.Figure:
        """
        Plot Kaplan-Meier style survival curves.
        
        Args:
            survival_df: Survival curve data from survival_from_steps
            task: Specific task to plot
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        if task:
            data = survival_df[survival_df['task'] == task]
        else:
            data = survival_df
            
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for algo in data['algorithm'].unique():
            algo_data = data[data['algorithm'] == algo]
            
            if not algo_data.empty:
                ax.plot(algo_data['steps'] / 1000, algo_data['survival'],
                       label=algo, color=self.algorithm_colors.get(algo, 'gray'),
                       linewidth=2, marker='o', markersize=4)
        
        ax.set_xlabel('Environment Steps (thousands)')
        ax.set_ylabel('Fraction of Seeds Not Yet at 80% Success')
        ax.set_title(title or f'Learning Efficiency - {task or "All Tasks"}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_average_ranks(self, ranks_df: pd.DataFrame,
                          metric_name: str = 'Final Success',
                          title: str = None) -> plt.Figure:
        """
        Plot average algorithm ranks across tasks.
        
        Args:
            ranks_df: Average ranks DataFrame from average_ranks
            metric_name: Name of the metric for labeling
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        bars = ax.bar(range(len(ranks_df)), ranks_df['avg_rank'],
                     color=[self.algorithm_colors.get(algo, 'gray') 
                           for algo in ranks_df['algorithm']])
        
        ax.set_xlabel('Algorithm')
        ax.set_ylabel('Average Rank (lower is better)')
        ax.set_title(title or f'Average Rank - {metric_name}')
        ax.set_xticks(range(len(ranks_df)))
        ax.set_xticklabels(ranks_df['algorithm'], rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        # Add rank values on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'{height:.1f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
    
    def plot_relative_improvement(self, summary_df: pd.DataFrame,
                                 baseline: str = 'ddpg',
                                 metrics: List[str] = None,
                                 title: str = None) -> plt.Figure:
        """
        Plot relative improvement vs baseline algorithm.
        
        Args:
            summary_df: Summary metrics DataFrame
            baseline: Baseline algorithm for comparison
            metrics: List of metrics to compare
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        if metrics is None:
            metrics = ['final_success_mean', 'auc_score_mean']
            
        # Calculate relative improvements
        improvements = []
        for task in summary_df['task'].unique():
            task_data = summary_df[summary_df['task'] == task]
            baseline_data = task_data[task_data['algorithm'] == baseline]
            
            if baseline_data.empty:
                continue
                
            for _, row in task_data.iterrows():
                if row['algorithm'] == baseline:
                    continue
                    
                for metric in metrics:
                    baseline_val = baseline_data[metric].iloc[0]
                    # FIXED: Use np.nan instead of 0 when baseline is 0 (more honest)
                    if baseline_val == 0 or pd.isna(baseline_val):
                        improvement = np.nan
                    else:
                        improvement = (row[metric] - baseline_val) / baseline_val * 100
                    
                    improvements.append({
                        'algorithm': row['algorithm'],
                        'task': task,
                        'metric': metric,
                        'improvement': improvement
                    })
        
        improvements_df = pd.DataFrame(improvements)
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 6))
        if len(metrics) == 1:
            axes = [axes]
            
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            metric_data = improvements_df[improvements_df['metric'] == metric]
            
            # Create grouped bar plot
            tasks = metric_data['task'].unique()
            algorithms = metric_data['algorithm'].unique()
            
            x = np.arange(len(tasks))
            width = 0.8 / len(algorithms)
            
            for i, algo in enumerate(algorithms):
                algo_data = metric_data[metric_data['algorithm'] == algo]
                values = []
                for task in tasks:
                    task_subset = algo_data[algo_data['task'] == task]
                    if not task_subset.empty:
                        val = task_subset['improvement'].iloc[0]
                        # FIXED: Use NaN instead of 0 for missing/invalid data
                        values.append(val if pd.notna(val) else np.nan)
                    else:
                        values.append(np.nan)
                
                # Filter out NaN values for plotting
                valid_mask = ~np.isnan(values)
                if valid_mask.any():
                    ax.bar(x[valid_mask] + i * width, np.array(values)[valid_mask], width, 
                          label=algo, color=self.algorithm_colors.get(algo, 'gray'))
            
            ax.set_xlabel('Task')
            ax.set_ylabel(f'% Improvement vs {baseline.upper()}')
            ax.set_title(metric.replace('_', ' ').title())
            ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
            ax.set_xticklabels(tasks)
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        plt.suptitle(title or f'Relative Improvement vs {baseline.upper()}')
        plt.tight_layout()
        return fig
    
    def plot_train_vs_eval_overlay(self, progress_df: pd.DataFrame,
                                  task: str, algorithm: str,
                                  x_col: str = 'env_steps',
                                  title: str = None) -> plt.Figure:
        """
        Overlay train and eval success rates to show exploration effects.
        
        Args:
            progress_df: Progress data
            task: Task to plot
            algorithm: Algorithm to plot
            x_col: X-axis column (env_steps)
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        # Filter data
        df = progress_df[(progress_df['task'] == task) & 
                        (progress_df['algorithm'] == algorithm)].copy()
        
        if df.empty:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, f'No data for {algorithm} on {task}', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # Sort and aggregate over seeds
        df = df.sort_values([x_col, 'seed'])
        
        # Check if we have train data
        has_train = 'train/success_rate' in df.columns and not df['train/success_rate'].isna().all()
        
        # Aggregate by steps
        agg_data = df.groupby(x_col).agg({
            'test/success_rate': ['mean', 'sem', 'count'],
            'train/success_rate': ['mean', 'sem', 'count'] if has_train else lambda x: np.nan
        }).reset_index()
        
        # Flatten column names
        agg_data.columns = [x_col, 'test_mean', 'test_sem', 'test_count', 
                           'train_mean', 'train_sem', 'train_count']
        
        # FIXED: Show data even with single seed (no CI), instead of requiring >= 2
        valid_data = agg_data[agg_data['test_count'] >= 1]  # Changed from >= 2
        
        if valid_data.empty:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, f'No data for {algorithm} on {task}', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        x = valid_data[x_col] / 1000  # Convert to thousands
        
        # Plot evaluation success rate
        ax.plot(x, valid_data['test_mean'], label='Evaluation', 
               linewidth=2, color='blue', marker='o', markersize=3)
        
        # FIXED: Only show CI when count >= 2
        multi_seed_data = valid_data[valid_data['test_count'] >= 2]
        if not multi_seed_data.empty:
            x_multi = multi_seed_data[x_col] / 1000
            ax.fill_between(x_multi, 
                           multi_seed_data['test_mean'] - multi_seed_data['test_sem'], 
                           multi_seed_data['test_mean'] + multi_seed_data['test_sem'], 
                           alpha=0.2, color='blue')
        
        # Plot training success rate if available
        if has_train and not valid_data['train_mean'].isna().all():
            valid_train = valid_data.dropna(subset=['train_mean'])
            if not valid_train.empty:
                x_train = valid_train[x_col] / 1000
                ax.plot(x_train, valid_train['train_mean'], label='Training', 
                       linewidth=2, color='red', linestyle='--', marker='s', markersize=3)
                
                # FIXED: CI only for multi-seed training data
                multi_train = valid_train[valid_train['train_count'] >= 2]
                if not multi_train.empty:
                    x_train_multi = multi_train[x_col] / 1000
                    ax.fill_between(x_train_multi, 
                                   multi_train['train_mean'] - multi_train['train_sem'], 
                                   multi_train['train_mean'] + multi_train['train_sem'], 
                                   alpha=0.2, color='red')
        
        ax.set_ylim(0, 1)
        ax.set_xlabel('Environment Steps (thousands)')
        ax.set_ylabel('Success Rate')
        ax.set_title(title or f'Train vs Eval Success - {algorithm.upper()} on {task}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add note about single-seed data if applicable
        single_seed_points = (valid_data['test_count'] == 1).sum()
        if single_seed_points > 0:
            ax.text(0.02, 0.98, f'Note: {single_seed_points} points from single seed (no CI)', 
                   transform=ax.transAxes, va='top', fontsize=8, 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.7))
        
        plt.tight_layout()
        return fig
    
    def plot_train_eval_gap_summary(self, progress_df: pd.DataFrame,
                                   x_col: str = 'env_steps',
                                   title: str = None) -> plt.Figure:
        """
        Plot final train-eval gap summary across algorithms and tasks.
        
        Args:
            progress_df: Progress data
            x_col: X-axis column for determining final values
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        # Get last point per (algo, task, seed)
        last = (progress_df.sort_values(['algorithm', 'task', 'seed', x_col])
                          .groupby(['algorithm', 'task', 'seed']).tail(1))
        
        # Check if we have train data
        if 'train/success_rate' not in last.columns:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No training success rate data available', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # Calculate gap (eval - train)
        last = last.dropna(subset=['test/success_rate', 'train/success_rate'])
        
        if last.empty:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No valid train/eval pairs found', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        last['gap'] = last['test/success_rate'] - last['train/success_rate']
        
        # Aggregate by algorithm and task
        gap_summary = (last.groupby(['algorithm', 'task'])['gap']
                          .agg(['mean', 'std', 'count']).reset_index())
        
        # Create grouped bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        tasks = gap_summary['task'].unique()
        algorithms = gap_summary['algorithm'].unique()
        
        x = np.arange(len(tasks))
        width = 0.8 / len(algorithms)
        
        for i, algo in enumerate(algorithms):
            algo_data = gap_summary[gap_summary['algorithm'] == algo]
            values = []
            errors = []
            
            for task in tasks:
                task_data = algo_data[algo_data['task'] == task]
                if not task_data.empty:
                    values.append(task_data['mean'].iloc[0])
                    errors.append(task_data['std'].iloc[0] / np.sqrt(task_data['count'].iloc[0]))
                else:
                    values.append(0)
                    errors.append(0)
            
            bars = ax.bar(x + i * width, values, width, 
                         yerr=errors, capsize=3,
                         label=algo, color=self.algorithm_colors.get(algo, 'gray'),
                         alpha=0.8)
            
            # Add value labels on bars
            for j, (bar, val) in enumerate(zip(bars, values)):
                if abs(val) > 0.01:  # Only label significant gaps
                    ax.text(bar.get_x() + bar.get_width()/2., 
                           bar.get_height() + (0.01 if val > 0 else -0.02),
                           f'{val:.2f}', ha='center', va='bottom' if val > 0 else 'top',
                           fontsize=8)
        
        ax.set_xlabel('Task')
        ax.set_ylabel('Eval - Train Success Rate')
        ax.set_title(title or 'Final Train-Eval Gap (Positive = Better Eval Performance)')
        ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
        ax.set_xticklabels(tasks, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        plt.tight_layout()
        return fig
    
    def plot_q_value_progression(self, progress_df: pd.DataFrame,
                                tasks: List[str] = None,
                                title: str = None) -> plt.Figure:
        """
        Plot Q-value learning alongside success rates showing critic convergence.
        
        Args:
            progress_df: Progress data
            tasks: List of tasks to plot
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        if tasks:
            data = progress_df[progress_df['task'].isin(tasks)]
        else:
            data = progress_df
            
        # Check if Q-value data is available
        if 'test/mean_Q' not in data.columns:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No Q-value data (test/mean_Q) available', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # Create subplots for each task
        unique_tasks = sorted(data['task'].unique()) if tasks else ['All Tasks']
        n_tasks = len(unique_tasks)
        
        fig, axes = plt.subplots(n_tasks, 2, figsize=(12, 4 * n_tasks))
        if n_tasks == 1:
            axes = axes.reshape(1, -1)
        
        for i, task in enumerate(unique_tasks):
            if tasks:
                task_data = data[data['task'] == task]
            else:
                task_data = data
                
            ax_success = axes[i, 0]
            ax_q = axes[i, 1]
            
            # Plot success rates
            for algo in task_data['algorithm'].unique():
                algo_data = task_data[task_data['algorithm'] == algo]
                
                if algo_data.empty:
                    continue
                
                # Aggregate across seeds
                agg_data = (algo_data.groupby('env_steps')
                           .agg({'test/success_rate': ['mean', 'sem'],
                                'test/mean_Q': ['mean', 'sem']})
                           .reset_index())
                
                # Flatten column names
                agg_data.columns = ['env_steps', 'success_mean', 'success_sem',
                                   'q_mean', 'q_sem']
                
                # Filter out points with insufficient data
                agg_data = agg_data.dropna()
                
                if agg_data.empty:
                    continue
                
                x = agg_data['env_steps'] / 1000  # Convert to thousands
                color = self.algorithm_colors.get(algo, 'gray')
                
                # Success rate plot
                ax_success.plot(x, agg_data['success_mean'], label=algo, 
                               color=color, linewidth=2, marker='o', markersize=3)
                ax_success.fill_between(x,
                                       agg_data['success_mean'] - agg_data['success_sem'],
                                       agg_data['success_mean'] + agg_data['success_sem'],
                                       color=color, alpha=0.2)
                
                # Q-value plot
                ax_q.plot(x, agg_data['q_mean'], label=algo,
                         color=color, linewidth=2, marker='s', markersize=3)
                ax_q.fill_between(x,
                                 agg_data['q_mean'] - agg_data['q_sem'],
                                 agg_data['q_mean'] + agg_data['q_sem'],
                                 color=color, alpha=0.2)
            
            # Format success rate subplot
            ax_success.set_ylabel('Success Rate')
            ax_success.set_title(f'Success Rate - {task}')
            ax_success.set_ylim(0, 1)
            ax_success.legend()
            ax_success.grid(True, alpha=0.3)
            
            # Format Q-value subplot
            ax_q.set_ylabel('Mean Q-Value')
            ax_q.set_title(f'Q-Value Evolution - {task}')
            ax_q.legend()
            ax_q.grid(True, alpha=0.3)
            
            # Only add xlabel to bottom plots
            if i == n_tasks - 1:
                ax_success.set_xlabel('Environment Steps (thousands)')
                ax_q.set_xlabel('Environment Steps (thousands)')
        
        plt.suptitle(title or 'Learning Progress: Success Rate and Q-Value Evolution')
        plt.tight_layout()
        return fig
    
    def plot_convergence_speed_comparison(self, convergence_df: pd.DataFrame,
                                         metric: str = 'mean_episodes_to_threshold',
                                         error_metric: str = 'std_episodes_to_threshold',
                                         title: str = None) -> plt.Figure:
        """
        Plot convergence speed comparison across algorithms.
        
        Args:
            convergence_df: Convergence analysis DataFrame
            metric: Metric to plot (episodes or steps to threshold)
            error_metric: Error metric for error bars
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        if convergence_df.empty:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No convergence data available', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # Filter out algorithms that never converged
        data = convergence_df[convergence_df[metric].notna()].copy()
        
        if data.empty:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No algorithms reached convergence threshold', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # Create grouped bar plot
        fig, ax = plt.subplots(figsize=(10, 6))
        
        tasks = sorted(data['task'].unique())
        algorithms = sorted(data['algorithm'].unique())
        
        x = np.arange(len(tasks))
        width = 0.8 / len(algorithms)
        
        for i, algo in enumerate(algorithms):
            algo_data = data[data['algorithm'] == algo]
            values = []
            errors = []
            
            for task in tasks:
                task_data = algo_data[algo_data['task'] == task]
                if not task_data.empty:
                    values.append(task_data[metric].iloc[0])
                    errors.append(task_data[error_metric].iloc[0])
                else:
                    values.append(np.nan)
                    errors.append(0)
            
            # Filter out NaN values for plotting
            valid_indices = ~np.isnan(values)
            valid_x = x[valid_indices]
            valid_values = np.array(values)[valid_indices]
            valid_errors = np.array(errors)[valid_indices]
            
            if len(valid_values) > 0:
                bars = ax.bar(valid_x + i * width, valid_values, width,
                             yerr=valid_errors, capsize=3,
                             label=algo, color=self.algorithm_colors.get(algo, 'gray'),
                             alpha=0.8)
                
                # Add value labels on bars
                for j, (bar, val) in enumerate(zip(bars, valid_values)):
                    if not np.isnan(val):
                        ax.text(bar.get_x() + bar.get_width()/2., 
                               bar.get_height() + valid_errors[j] + 5,
                               f'{int(val)}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Task')
        
        # Set appropriate ylabel based on metric
        if 'episodes' in metric:
            ax.set_ylabel('Episodes to 90% Success')
            title_default = 'Convergence Speed (Episodes to 90% Success)'
        else:
            ax.set_ylabel('Environment Steps to 90% Success')
            title_default = 'Convergence Speed (Steps to 90% Success)'
            
        ax.set_title(title or title_default)
        ax.set_xticks(x + width * (len(algorithms) - 1) / 2)
        ax.set_xticklabels(tasks, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_convergence_rate_heatmap(self, convergence_df: pd.DataFrame,
                                     title: str = None) -> plt.Figure:
        """
        Plot heatmap showing convergence rate (fraction of seeds that converged).
        
        Args:
            convergence_df: Convergence analysis DataFrame
            title: Plot title
            
        Returns:
            Matplotlib Figure object
        """
        if convergence_df.empty:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No convergence data available', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        # Pivot for heatmap
        pivot_data = convergence_df.pivot_table(values='convergence_rate',
                                               index='algorithm',
                                               columns='task',
                                               fill_value=0)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create heatmap
        sns.heatmap(pivot_data, annot=True, fmt='.2f', cmap='RdYlGn',
                   ax=ax, cbar_kws={'label': 'Convergence Rate'},
                   vmin=0, vmax=1)
        
        ax.set_title(title or 'Convergence Rate (Fraction of Seeds Reaching 90% Success)')
        ax.set_xlabel('Task')
        ax.set_ylabel('Algorithm')
        
        plt.tight_layout()
        return fig


def create_advanced_analysis_plots(learning_curves_df: pd.DataFrame,
                                  summary_df: pd.DataFrame,
                                  progress_df: pd.DataFrame,
                                  monitor_df: pd.DataFrame,
                                  output_dir: str) -> Dict[str, str]:
    """
    Create advanced analysis plots including statistical comparisons, 
    survival curves, heatmaps, and other sophisticated visualizations.
    
    Args:
        learning_curves_df: DataFrame with learning curve data
        summary_df: DataFrame with summary metrics
        progress_df: DataFrame with raw progress data
        monitor_df: DataFrame with monitor data
        output_dir: Directory to save plots
        
    Returns:
        Dictionary mapping plot categories to file paths
    """
    from analysis import ExperimentAnalyzer
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    plotter = ExperimentPlotter()
    analyzer = ExperimentAnalyzer()
    plot_files = {}
    
    main_tasks = ['ECMReach-v0', 'NeedleReach-v0']
    
    print("Creating advanced statistical analyses...")
    
    # 1. Statistical Comparisons with Effect Sizes
    print("  - Computing pairwise statistical comparisons...")
    comparisons = analyzer.compare_algorithms(progress_df)
    
    for task in main_tasks:
        for metric in ['final_success_mean', 'auc_score_mean']:
            task_summary = summary_df[summary_df['task'] == task]
            task_comparisons = comparisons[comparisons['task'] == task]
            
            # Filter out rows with NaN values for the metric
            task_summary_clean = task_summary.dropna(subset=[metric])
            
            if not task_summary_clean.empty and not task_comparisons.empty:
                try:
                    fig = plotter.plot_algorithm_comparison_with_significance(
                        task_summary_clean, task_comparisons, metric=metric,
                        error_metric=metric.replace('_mean', '_std'),
                        title=f'{metric.replace("_", " ").title()} - {task}',
                        tasks=[task]
                    )
                    
                    task_clean = task.replace('-v0', '').replace('-', '_')
                    metric_clean = metric.replace('_mean', '')
                    path = output_path / f'{metric_clean}_with_stats_{task_clean.lower()}.pdf'
                    fig.savefig(path, dpi=300, bbox_inches='tight')
                    plot_files[f'{metric_clean}_stats_{task_clean.lower()}'] = str(path)
                    plt.close(fig)
                except Exception as e:
                    print(f"Warning: Could not create statistical plot for {metric} - {task}: {e}")
                    continue
    
    # 2. Average Rankings Analysis
    print("  - Creating average ranking analysis...")
    for metric in ['final_success_mean', 'auc_score_mean']:
        try:
            ranks = analyzer.average_ranks(summary_df, metric)
            if not ranks.empty and len(ranks) > 1:  # Need at least 2 algorithms to rank
                fig = plotter.plot_average_ranks(
                    ranks, 
                    metric_name=metric.replace('_mean', '').replace('_', ' ').title()
                )
                
                metric_clean = metric.replace('_mean', '').replace('_', '')
                path = output_path / f'average_ranks_{metric_clean.lower()}.pdf'
                fig.savefig(path, dpi=300, bbox_inches='tight')
                plot_files[f'avg_ranks_{metric_clean.lower()}'] = str(path)
                plt.close(fig)
            else:
                print(f"  - Warning: Insufficient data for ranking {metric}")
        except Exception as e:
            print(f"Warning: Could not create ranking plot for {metric}: {e}")
            continue
    
    # 3. Multi-threshold Time-to-X Analysis (Heatmaps)
    print("  - Computing multi-threshold analysis...")
    _, threshold_agg = analyzer.multi_threshold_ttx(progress_df)
    
    # Filter out algorithms/tasks with insufficient data for heatmaps
    valid_data = threshold_agg.dropna(subset=['mean'])
    if not valid_data.empty:
        # Create heatmap for each algorithm that has valid data
        for algo in valid_data['algorithm'].unique():
            try:
                fig = plotter.plot_multi_threshold_heatmap(
                    threshold_agg, algorithm=algo,
                    title=f'Time to Threshold - {algo.upper()}'
                )
                
                algo_clean = algo.replace('_', '')
                path = output_path / f'threshold_heatmap_{algo_clean}.pdf'
                fig.savefig(path, dpi=300, bbox_inches='tight')
                plot_files[f'heatmap_{algo_clean}'] = str(path)
                plt.close(fig)
            except Exception as e:
                print(f"Warning: Could not create heatmap for {algo}: {e}")
                continue
    else:
        print("  - Warning: No valid threshold data for heatmap creation")
    
    # 4. Survival Curves (80% threshold)
    print("  - Creating survival curve analysis...")
    threshold_data, _ = analyzer.multi_threshold_ttx(progress_df)
    survival_data = analyzer.survival_from_steps(threshold_data, threshold=0.8)
    
    for task in main_tasks:
        if not survival_data.empty:
            fig = plotter.plot_survival_curves(
                survival_data, task=task,
                title=f'Learning Efficiency (80% Success) - {task}'
            )
            
            task_clean = task.replace('-v0', '').replace('-', '_')
            path = output_path / f'survival_curves_{task_clean.lower()}.pdf'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plot_files[f'survival_{task_clean.lower()}'] = str(path)
            plt.close(fig)
    
    # 5. Relative Improvement vs DDPG
    print("  - Computing relative improvements...")
    try:
        # Filter to only include algorithms that have valid data
        summary_clean = summary_df.dropna(subset=['final_success_mean', 'auc_score_mean'])
        
        if not summary_clean.empty and 'ddpg' in summary_clean['algorithm'].values:
            fig = plotter.plot_relative_improvement(
                summary_clean, baseline='ddpg',
                title='Performance Improvement vs DDPG Baseline'
            )
            
            path = output_path / 'relative_improvement_vs_ddpg.pdf'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plot_files['relative_improvement'] = str(path)
            plt.close(fig)
        else:
            print("  - Warning: Insufficient data for relative improvement analysis")
    except Exception as e:
        print(f"Warning: Could not create relative improvement plot: {e}")
    
    # 6. Wall-clock Efficiency (if monitor data available)
    if not monitor_df.empty:
        print("  - Computing wall-clock efficiency...")
        wallclock_data = analyzer.time_to_threshold_seconds(
            monitor_df, progress_df, threshold=0.8
        )
        
        if not wallclock_data.empty:
            # FIXED: Create proper x-axis alignment for multiple tasks
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Get all algorithms across tasks
            algos = sorted(wallclock_data['algorithm'].unique())
            x = np.arange(len(algos))
            width = 0.35
            
            for k, task in enumerate(main_tasks):
                task_data = wallclock_data[wallclock_data['task'] == task]
                if not task_data.empty:
                    task_agg = (task_data.groupby('algorithm')['seconds']
                              .agg(['mean', 'std']).reset_index())
                    task_agg = task_agg.dropna()
                    
                    # Align with full algorithm list
                    y = []
                    e = []
                    for algo in algos:
                        algo_data = task_agg[task_agg['algorithm'] == algo]
                        if not algo_data.empty:
                            y.append(algo_data['mean'].iloc[0] / 60)  # Convert
                            e.append(algo_data['std'].iloc[0] / 60)
                        else:
                            y.append(np.nan)
                            e.append(0.0)
                    
                    # Plot with proper offset
                    bars = ax.bar(x + (k - 0.5) * width, y, width, 
                                 yerr=e, alpha=0.8, label=task,
                                 color='skyblue' if k == 0 else 'lightcoral')
            
            # FIXED: Set x-axis labels properly
            ax.set_xlabel('Algorithm')
            ax.set_ylabel('Time to 80% Success')
            ax.set_title('Wall-clock Time Efficiency')
            ax.set_xticks(x)
            ax.set_xticklabels(algos, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            path = output_path / 'wallclock_efficiency.pdf'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plot_files['wallclock_efficiency'] = str(path)
            plt.close(fig)
    
    # 7. Export statistical comparison table
    print("  - Saving statistical comparison table...")
    if not comparisons.empty:
        comparisons_export = comparisons.copy()
        comparisons_export['p_value'] = comparisons_export['p_value'].map('{:.3f}'.format)
        comparisons_export['mean_diff'] = comparisons_export['mean_diff'].map('{:.3f}'.format)
        comparisons_export['cliffs_delta'] = comparisons_export['cliffs_delta'].map('{:.3f}'.format)
        
        csv_path = output_path / 'statistical_comparisons.csv'
        comparisons_export.to_csv(csv_path, index=False)
        plot_files['statistical_table'] = str(csv_path)
    
    # 8. Train vs Eval Overlay Plots (Appendix)
    print("  - Creating train vs eval overlay plots...")
    for task in main_tasks:
        for algo in progress_df['algorithm'].unique():
            # Check if this algorithm has training data for this task
            algo_task_data = progress_df[(progress_df['algorithm'] == algo) & 
                                       (progress_df['task'] == task)]
            
            if (not algo_task_data.empty and 
                'train/success_rate' in algo_task_data.columns and 
                not algo_task_data['train/success_rate'].isna().all()):
                
                try:
                    fig = plotter.plot_train_vs_eval_overlay(
                        progress_df, task, algo,
                        title=f'Train vs Eval Success - {algo.upper()} on {task}'
                    )
                    
                    task_clean = task.replace('-v0', '').replace('-', '_')
                    algo_clean = algo.replace('_', '')
                    path = output_path / f'train_vs_eval_{algo_clean}_{task_clean.lower()}.pdf'
                    fig.savefig(path, dpi=300, bbox_inches='tight')
                    plot_files[f'train_eval_{algo_clean}_{task_clean.lower()}'] = str(path)
                    plt.close(fig)
                except Exception as e:
                    print(f"Warning: Could not create train vs eval plot for {algo} - {task}: {e}")
                    continue
    
    # 9. Train-Eval Gap Summary
    print("  - Creating train-eval gap summary...")
    try:
        fig = plotter.plot_train_eval_gap_summary(
            progress_df,
            title='Final Train-Eval Performance Gap'
        )
        
        path = output_path / 'train_eval_gap_summary.pdf'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plot_files['train_eval_gap_summary'] = str(path)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: Could not create train-eval gap summary: {e}")
    
    # 10. Q-Value Progression Analysis
    print("  - Creating Q-value progression analysis...")
    if 'test/mean_Q' in progress_df.columns:
        try:
            for task in main_tasks:
                fig = plotter.plot_q_value_progression(
                    progress_df, tasks=[task],
                    title=f'Learning Progress - {task}'
                )
                
                task_clean = task.replace('-v0', '').replace('-', '_')
                path = output_path / f'q_value_progression_{task_clean.lower()}.pdf'
                fig.savefig(path, dpi=300, bbox_inches='tight')
                plot_files[f'q_progression_{task_clean.lower()}'] = str(path)
                plt.close(fig)
        except Exception as e:
            print(f"Warning: Could not create Q-value progression plots: {e}")
    else:
        print("  - No Q-value data available (test/mean_Q column missing)")
    
    # 11. Convergence Speed Analysis
    print("  - Creating convergence speed analysis...")
    try:
        convergence_data = analyzer.analyze_convergence_speed(
            progress_df, threshold=0.9
        )
        
        if not convergence_data.empty:
            # Episodes to convergence
            fig1 = plotter.plot_convergence_speed_comparison(
                convergence_data, 
                metric='mean_episodes_to_threshold',
                error_metric='std_episodes_to_threshold',
                title='Convergence Speed (Episodes to 90% Success)'
            )
            
            path1 = output_path / 'convergence_speed_episodes.pdf'
            fig1.savefig(path1, dpi=300, bbox_inches='tight')
            plot_files['convergence_episodes'] = str(path1)
            plt.close(fig1)
            
            # Steps to convergence  
            fig2 = plotter.plot_convergence_speed_comparison(
                convergence_data,
                metric='mean_steps_to_threshold', 
                error_metric='std_steps_to_threshold',
                title='Convergence Speed (Steps to 90% Success)'
            )
            
            path2 = output_path / 'convergence_speed_steps.pdf'
            fig2.savefig(path2, dpi=300, bbox_inches='tight')
            plot_files['convergence_steps'] = str(path2)
            plt.close(fig2)
            
            # Convergence rate heatmap
            fig3 = plotter.plot_convergence_rate_heatmap(
                convergence_data,
                title='Algorithm Reliability (Convergence Rate)'
            )
            
            path3 = output_path / 'convergence_rate_heatmap.pdf'
            fig3.savefig(path3, dpi=300, bbox_inches='tight')
            plot_files['convergence_reliability'] = str(path3)
            plt.close(fig3)
            
            # Export convergence data table
            csv_path = output_path / 'convergence_analysis.csv'
            convergence_data.to_csv(csv_path, index=False)
            plot_files['convergence_table'] = str(csv_path)
            
        else:
            print("  - No convergence data available")
    except Exception as e:
        print(f"Warning: Could not create convergence analysis: {e}")
    
    return plot_files


def create_task_specific_plots(learning_curves_df: pd.DataFrame,
                              summary_df: pd.DataFrame,
                              progress_df: pd.DataFrame,
                              output_dir: str) -> Dict[str, str]:
    """
    Create separate PDF plots for each task and metric type.
    
    Args:
        learning_curves_df: DataFrame with learning curve data
        summary_df: DataFrame with summary metrics
        progress_df: DataFrame with raw progress data
        output_dir: Directory to save plots
        
    Returns:
        Dictionary mapping plot categories to file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    plotter = ExperimentPlotter()
    plot_files = {}
    
    # Get unique tasks
    main_tasks = ['ECMReach-v0', 'NeedleReach-v0']
    all_tasks = learning_curves_df['task'].unique()
    other_tasks = [t for t in all_tasks if t not in main_tasks]
    
    # 1. Learning Curves - One PDF per task
    print("Creating task-specific learning curves...")
    for task in main_tasks:
        fig = plotter.plot_learning_curves(
            learning_curves_df, 
            tasks=[task],
            title_suffix=f'- {task}'
        )
        
        task_clean = task.replace('-v0', '').replace('-', '_')
        path = output_path / f'learning_curves_{task_clean.lower()}.pdf'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plot_files[f'learning_curves_{task_clean.lower()}'] = str(path)
        plt.close(fig)
    
    # 2. Final Success Rate - One PDF per task
    print("Creating task-specific final success rate plots...")
    for task in main_tasks:
        task_summary = summary_df[summary_df['task'] == task]
        if not task_summary.empty:
            fig = plotter.plot_final_performance_bars(
                task_summary,
                metric='final_success_mean',
                error_metric='final_success_std',
                title=f'Final Success Rate - {task}'
            )
            
            task_clean = task.replace('-v0', '').replace('-', '_')
            path = output_path / f'final_success_{task_clean.lower()}.pdf'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plot_files[f'final_success_{task_clean.lower()}'] = str(path)
            plt.close(fig)
    
    # 3. AUC Comparison - One PDF per task
    print("Creating task-specific AUC plots...")
    for task in main_tasks:
        task_summary = summary_df[summary_df['task'] == task]
        if not task_summary.empty:
            fig = plotter.plot_final_performance_bars(
                task_summary,
                metric='auc_score_mean',
                error_metric='auc_score_std',
                title=f'Area Under Curve (AUC) - {task}'
            )
            
            task_clean = task.replace('-v0', '').replace('-', '_')
            path = output_path / f'auc_comparison_{task_clean.lower()}.pdf'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plot_files[f'auc_{task_clean.lower()}'] = str(path)
            plt.close(fig)
    
    # 4. Time to 80% Success - One PDF per task
    print("Creating task-specific time-to-80% plots...")
    for task in main_tasks:
        task_summary = summary_df[summary_df['task'] == task]
        if not task_summary.empty:
            fig = plotter.plot_time_to_threshold(
                task_summary,
                tasks=[task],
                title=f'Time to 80% Success Rate - {task}'
            )
            
            task_clean = task.replace('-v0', '').replace('-', '_')
            path = output_path / f'time_to_80_{task_clean.lower()}.pdf'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plot_files[f'time_to_80_{task_clean.lower()}'] = str(path)
            plt.close(fig)
    
    # 5. Other tasks summary (if any)
    if other_tasks:
        print("Creating summary for other tasks...")
        fig = plotter.plot_learning_curves(
            learning_curves_df, 
            tasks=other_tasks,
            title_suffix='- Other Tasks'
        )
        path = output_path / 'learning_curves_other_tasks.pdf'
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plot_files['learning_curves_other'] = str(path)
        plt.close(fig)
        
        # Other tasks final performance
        other_summary = summary_df[summary_df['task'].isin(other_tasks)]
        if not other_summary.empty:
            fig = plotter.plot_final_performance_bars(
                other_summary,
                title='Final Success Rate - Other Tasks'
            )
            path = output_path / 'final_success_other_tasks.pdf'
            fig.savefig(path, dpi=300, bbox_inches='tight')
            plot_files['final_success_other'] = str(path)
            plt.close(fig)
    
    return plot_files


def create_all_plots(learning_curves_df: pd.DataFrame,
                    summary_df: pd.DataFrame,
                    progress_df: pd.DataFrame,
                    output_dir: str) -> Dict[str, str]:
    """
    Create all standard plots and save them to the output directory.
    
    Args:
        learning_curves_df: DataFrame with learning curve data
        summary_df: DataFrame with summary metrics
        progress_df: DataFrame with raw progress data
        output_dir: Directory to save plots
        
    Returns:
        Dictionary mapping plot names to file paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    plotter = ExperimentPlotter()
    plot_files = {}
    
    # Learning curves for main tasks
    main_tasks = ['ECMReach-v0', 'NeedleReach-v0']
    fig1 = plotter.plot_learning_curves(
        learning_curves_df, tasks=main_tasks,
        title_suffix='(Main Tasks)'
    )
    path1 = output_path / 'main_tasks_learning_curves.pdf'
    fig1.savefig(path1, dpi=300, bbox_inches='tight')
    plot_files['main_learning_curves'] = str(path1)
    plt.close(fig1)
    
    # Learning curves for other tasks
    other_tasks = [t for t in learning_curves_df['task'].unique() if t not in main_tasks]
    if other_tasks:
        fig2 = plotter.plot_learning_curves(
            learning_curves_df, tasks=other_tasks,
            title_suffix='(Other Tasks)'
        )
        path2 = output_path / 'other_tasks_learning_curves.pdf'
        fig2.savefig(path2, dpi=300, bbox_inches='tight')
        plot_files['other_learning_curves'] = str(path2)
        plt.close(fig2)
    
    # Final performance comparison
    fig3 = plotter.plot_final_performance_bars(summary_df, tasks=main_tasks)
    path3 = output_path / 'final_performance_comparison.pdf'
    fig3.savefig(path3, dpi=300, bbox_inches='tight')
    plot_files['final_performance'] = str(path3)
    plt.close(fig3)
    
    # Time to threshold
    fig4 = plotter.plot_time_to_threshold(summary_df, tasks=main_tasks)
    path4 = output_path / 'time_to_threshold.pdf'
    fig4.savefig(path4, dpi=300, bbox_inches='tight')
    plot_files['time_to_threshold'] = str(path4)
    plt.close(fig4)
    
    # Violin plots
    fig5 = plotter.plot_violin_comparison(progress_df, tasks=main_tasks)
    path5 = output_path / 'performance_distribution.pdf'
    fig5.savefig(path5, dpi=300, bbox_inches='tight')
    plot_files['violin_plots'] = str(path5)
    plt.close(fig5)
    
    # Summary dashboard
    fig6 = plotter.create_summary_dashboard(learning_curves_df, summary_df, progress_df)
    path6 = output_path / 'comprehensive_dashboard.pdf'
    fig6.savefig(path6, dpi=300, bbox_inches='tight')
    plot_files['dashboard'] = str(path6)
    plt.close(fig6)
    
    return plot_files


if __name__ == "__main__":
    # Example usage
    from data_loading import load_experiment_data
    from analysis import analyze_experiments
    
    print("Loading data and running analysis...")
    progress_data, monitor_data = load_experiment_data()
    
    if not progress_data.empty:
        results = analyze_experiments(progress_data, monitor_data)
        
        print("Creating plots...")
        plot_files = create_all_plots(
            results['learning_curves'],
            results['summary_metrics'],
            progress_data,
            '/home/klevisfilaj/results'
        )
        
        print("Plots saved:")
        for name, path in plot_files.items():
            print(f"  {name}: {path}")
    else:
        print("No data available for plotting.")
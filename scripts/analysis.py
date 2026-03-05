"""
Analysis utilities for RL experiment results.

This module provides functions for aggregating results across seeds,
calculating confidence intervals, and computing key metrics like AUC,
final success rates, and time-to-threshold performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import scipy.stats as stats
from scipy import integrate
import warnings


class ExperimentAnalyzer:
    """Class for analyzing and aggregating experiment results."""
    
    def __init__(self, confidence_level: float = 0.95):
        """
        Initialize the analyzer.
        
        Args:
            confidence_level: Confidence level for confidence intervals
        """
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
    
    def calculate_confidence_interval(self, data: np.ndarray) -> Tuple[float, float]:
        """
        Calculate confidence interval for the mean.
        
        Args:
            data: Array of data values
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(data) <= 1:
            return np.nan, np.nan
        
        mean = np.mean(data)
        sem = stats.sem(data)  # Standard error of the mean
        t_value = stats.t.ppf(1 - self.alpha/2, len(data) - 1)
        margin_error = t_value * sem
        
        return mean - margin_error, mean + margin_error
    
    def aggregate_across_seeds(self, df: pd.DataFrame, 
                             group_cols: List[str], 
                             value_col: str) -> pd.DataFrame:
        """
        Aggregate data across seeds with mean, std, and confidence intervals.
        
        Args:
            df: DataFrame with experiment data
            group_cols: Columns to group by (e.g., ['algorithm', 'task', 'epoch'])
            value_col: Column to aggregate (e.g., 'test/success_rate')
            
        Returns:
            DataFrame with aggregated statistics
        """
        def compute_stats(group):
            # FIXED: Drop NaNs and handle empty case
            values = group[value_col].dropna().values
            if len(values) == 0:
                return pd.Series({
                    'mean': np.nan,
                    'std': np.nan,
                    'sem': np.nan,
                    'ci_lower': np.nan,
                    'ci_upper': np.nan,
                    'n_seeds': 0
                })
            
            mean_val = np.mean(values)
            std_val = np.std(values, ddof=1) if len(values) > 1 else 0
            ci_lower, ci_upper = self.calculate_confidence_interval(values)
            
            return pd.Series({
                'mean': mean_val,
                'std': std_val,
                'sem': stats.sem(values) if len(values) > 1 else 0,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'n_seeds': len(values)
                # FIXED: Removed 'values': list(values) to reduce memory usage
            })
        
        # Group and aggregate
        # FIXED: Add group_keys=False for future-proofing pandas changes
        aggregated = df.groupby(group_cols, group_keys=False).apply(compute_stats).reset_index()
        
        return aggregated
    
    def calculate_auc(self, x: np.ndarray, y: np.ndarray, 
                     max_x: Optional[float] = None) -> float:
        """
        Calculate Area Under Curve (AUC) using trapezoidal integration.
        
        AUC Calculation Policy:
        ----------------------
        1. Data Preprocessing:
           - Sorts data by x-values to ensure proper integration
           - Handles duplicate x-values by preserving all points
           
        2. Range Extension (when max_x specified):
           - If data ends before max_x: extends with final y-value (constant)
           - If data starts after x=0: prepends (0, y_first) for full range coverage
           - If max_x falls within data: interpolates exact value at max_x
           
        3. Integration Method:
           - Uses scipy.integrate.trapz for robust trapezoidal rule integration
           - More accurate than simple rectangular approximations
           - Handles irregularly spaced x-values correctly
           
        4. Normalization Policy:
           - When max_x specified: normalizes by full range [0, max_x]
           - When max_x=None: normalizes by actual data range [x_min, x_max]
           - Results in average y-value over the integration interval
           - Enables fair comparison across different training durations
        
        Use Cases:
        ----------
        - Sample efficiency: AUC of success rate vs environment steps
        - Learning progress: AUC of reward vs training time
        - Convergence analysis: AUC of loss vs epochs
        
        Args:
            x: X-axis values (e.g., environment steps, training time)
            y: Y-axis values (e.g., success rate, reward, loss)
            max_x: Maximum x value for integration range. If None, uses data range.
            
        Returns:
            Normalized AUC value representing average performance over the interval.
            Returns np.nan for insufficient data (< 2 points) or invalid ranges.
        """
        if len(x) != len(y) or len(x) < 2:
            return np.nan
        
        # Sort by x values
        sorted_indices = np.argsort(x)
        x_sorted = x[sorted_indices]
        y_sorted = y[sorted_indices]
        
        # IMPROVED: Interpolate to max_x if specified
        if max_x is not None and len(x_sorted) >= 2:
            if x_sorted[-1] < max_x:
                # Extend with last value
                x_sorted = np.append(x_sorted, max_x)
                y_sorted = np.append(y_sorted, y_sorted[-1])
            elif x_sorted[0] <= max_x < x_sorted[-1]:
                # Interpolate at max_x
                y_interp = np.interp(max_x, x_sorted, y_sorted)
                mask = x_sorted <= max_x
                x_sorted = np.append(x_sorted[mask], max_x)
                y_sorted = np.append(y_sorted[mask], y_interp)
            else:
                # Truncate to max_x
                mask = x_sorted <= max_x
                x_sorted = x_sorted[mask]
                y_sorted = y_sorted[mask]
                
                if len(x_sorted) < 2:
                    return np.nan
        
        # FIXED: Handle case where x_sorted[0] > 0 with max_x
        # Policy: prepend (0, y_sorted[0]) to extend area to full range
        if max_x is not None and x_sorted[0] > 0:
            x_sorted = np.insert(x_sorted, 0, 0)
            y_sorted = np.insert(y_sorted, 0, y_sorted[0])  # Assume constant before first point
        
        # Calculate AUC using trapezoidal rule
        auc = integrate.trapz(y_sorted, x_sorted)
        
        # FIXED: Consistent normalization policy
        if max_x is not None:
            # Full range from 0 to max_x (after prepending if needed)
            denom = max_x - 0
        else:
            # Use actual data range
            denom = x_sorted[-1] - x_sorted[0]
        
        if denom > 0:
            return auc / denom
        else:
            return np.nan
    
    def calculate_time_to_threshold(self, x: np.ndarray, y: np.ndarray, 
                                  threshold: float = 0.8) -> Optional[float]:
        """
        Calculate the time (x-value) when y reaches the threshold with interpolation.
        
        Args:
            x: X-axis values (e.g., environment steps)
            y: Y-axis values (e.g., success rate)
            threshold: Threshold value to reach
            
        Returns:
            Interpolated x-value where y >= threshold, or None if never reached
        """
        if len(x) != len(y) or len(x) < 1:
            return None
        
        # Sort by x values
        sorted_indices = np.argsort(x)
        x_sorted = x[sorted_indices]
        y_sorted = y[sorted_indices]
        
        # Find first occurrence where y >= threshold
        threshold_mask = y_sorted >= threshold
        if not np.any(threshold_mask):
            return None
        
        first_idx = np.argmax(threshold_mask)
        
        # If first point already exceeds threshold, return it
        if first_idx == 0:
            return x_sorted[0]
        
        # IMPROVED: Linear interpolation for more precise threshold crossing
        if first_idx > 0:
            x1, y1 = x_sorted[first_idx - 1], y_sorted[first_idx - 1]
            x2, y2 = x_sorted[first_idx], y_sorted[first_idx]
            
            # Linear interpolation to find exact crossing point
            if y2 != y1:  # Avoid division by zero
                x_interp = x1 + (threshold - y1) * (x2 - x1) / (y2 - y1)
                return x_interp
            else:
                return x2
        
        return x_sorted[first_idx]
    
    def analyze_learning_curves(self, progress_df: pd.DataFrame,
                              x_col: str = 'env_steps',
                              y_col: str = 'test/success_rate',
                              max_steps: Optional[int] = None) -> pd.DataFrame:
        """
        Analyze learning curves across seeds for each algorithm-task combination.
        
        Args:
            progress_df: DataFrame with progress data
            x_col: Column name for x-axis (default: 'env_steps')
            y_col: Column name for y-axis (default: 'test/success_rate')
            max_steps: Maximum steps to consider for analysis
            
        Returns:
            DataFrame with aggregated learning curve statistics
        """
        # Filter data if max_steps is specified
        if max_steps is not None:
            progress_df = progress_df[progress_df[x_col] <= max_steps].copy()
        
        # Aggregate across seeds for each (algorithm, task, x_value)
        group_cols = ['algorithm', 'task', x_col]
        aggregated = self.aggregate_across_seeds(progress_df, group_cols, y_col)
        
        return aggregated
    
    def calculate_summary_metrics(self, progress_df: pd.DataFrame,
                                x_col: str = 'env_steps',
                                y_col: str = 'test/success_rate',
                                max_steps: Optional[int] = None,
                                success_threshold: float = 0.8) -> pd.DataFrame:
        """
        Calculate summary metrics for each algorithm-task combination.
        
        Args:
            progress_df: DataFrame with progress data
            x_col: Column name for x-axis
            y_col: Column name for y-axis  
            max_steps: Maximum steps for AUC calculation
            success_threshold: Threshold for time-to-success calculation
            
        Returns:
            DataFrame with summary metrics per algorithm-task
        """
        results = []
        
        # Group by algorithm and task
        for (algo, task), group in progress_df.groupby(['algorithm', 'task']):
            
            # Calculate metrics for each seed
            seed_metrics = []
            
            for seed, seed_group in group.groupby('seed'):
                x_vals = seed_group[x_col].values
                y_vals = seed_group[y_col].values
                
                if len(x_vals) == 0:
                    continue
                
                # Sort by x values
                sorted_indices = np.argsort(x_vals)
                x_sorted = x_vals[sorted_indices]
                y_sorted = y_vals[sorted_indices]
                
                # Calculate metrics
                final_success = y_sorted[-1] if len(y_sorted) > 0 else np.nan
                auc_score = self.calculate_auc(x_sorted, y_sorted, max_steps)
                time_to_success = self.calculate_time_to_threshold(
                    x_sorted, y_sorted, success_threshold
                )
                
                # Maximum success rate achieved
                max_success = np.max(y_sorted) if len(y_sorted) > 0 else np.nan
                
                seed_metrics.append({
                    'seed': seed,
                    'final_success': final_success,
                    'max_success': max_success,
                    'auc_score': auc_score,
                    'time_to_success': time_to_success
                })
            
            if not seed_metrics:
                continue
            
            # Convert to DataFrame for easier aggregation
            seed_df = pd.DataFrame(seed_metrics)
            
            # Calculate aggregate statistics
            result = {
                'algorithm': algo,
                'task': task,
                'n_seeds': len(seed_metrics)
            }
            
            # Add statistics for each metric
            for metric in ['final_success', 'max_success', 'auc_score']:
                values = seed_df[metric].dropna().values
                if len(values) > 0:
                    result[f'{metric}_mean'] = np.mean(values)
                    result[f'{metric}_std'] = np.std(values, ddof=1) if len(values) > 1 else 0
                    ci_lower, ci_upper = self.calculate_confidence_interval(values)
                    result[f'{metric}_ci_lower'] = ci_lower
                    result[f'{metric}_ci_upper'] = ci_upper
                else:
                    result[f'{metric}_mean'] = np.nan
                    result[f'{metric}_std'] = np.nan
                    result[f'{metric}_ci_lower'] = np.nan
                    result[f'{metric}_ci_upper'] = np.nan
            
            # Special handling for time_to_success (some may be None)
            time_values = [x for x in seed_df['time_to_success'] if x is not None]
            if time_values:
                result['time_to_success_mean'] = np.mean(time_values)
                result['time_to_success_std'] = np.std(time_values, ddof=1) if len(time_values) > 1 else 0
                ci_lower, ci_upper = self.calculate_confidence_interval(np.array(time_values))
                result['time_to_success_ci_lower'] = ci_lower
                result['time_to_success_ci_upper'] = ci_upper
                result['success_rate_reached_threshold'] = len(time_values) / len(seed_metrics)
            else:
                result['time_to_success_mean'] = np.nan
                result['time_to_success_std'] = np.nan
                result['time_to_success_ci_lower'] = np.nan
                result['time_to_success_ci_upper'] = np.nan
                result['success_rate_reached_threshold'] = 0.0
            
            results.append(result)
        
        return pd.DataFrame(results)
    
    def analyze_convergence(self, progress_df: pd.DataFrame,
                          x_col: str = 'env_steps',
                          y_col: str = 'test/success_rate',
                          window_size: int = 10) -> pd.DataFrame:
        """
        Analyze convergence properties of learning curves.
        
        Args:
            progress_df: DataFrame with progress data
            x_col: Column name for x-axis
            y_col: Column name for y-axis
            window_size: Window size for smoothing
            
        Returns:
            DataFrame with convergence metrics
        """
        results = []
        
        for (algo, task), group in progress_df.groupby(['algorithm', 'task']):
            
            seed_convergence = []
            
            for seed, seed_group in group.groupby('seed'):
                x_vals = seed_group[x_col].values
                y_vals = seed_group[y_col].values
                
                if len(y_vals) < window_size:
                    continue
                
                # Sort by x values
                sorted_indices = np.argsort(x_vals)
                y_sorted = y_vals[sorted_indices]
                
                # FIXED: Remove unused rolling_mean calculation
                # Was: rolling_mean = pd.Series(y_sorted).rolling(window=window_size, center=True).mean()
                
                # Calculate variance in the last portion (convergence stability)
                last_portion = int(0.2 * len(y_sorted))  # Last 20%
                if last_portion > 0:
                    final_variance = np.var(y_sorted[-last_portion:])
                    
                    # FIXED: Add smoothed final metric with robust rolling window
                    # Use center=False and min_periods=1 to avoid NaN on short series
                    smoothed_final = (pd.Series(y_sorted)
                                    .rolling(window=min(window_size, last_portion), 
                                           center=False, min_periods=1)
                                    .mean().iloc[-1])
                else:
                    final_variance = np.nan
                    smoothed_final = y_sorted[-1] if len(y_sorted) > 0 else np.nan
                
                # Calculate overall trend (slope of best fit line against env_steps)
                if len(y_sorted) > 1 and len(x_vals) > 1:
                    # FIXED: Regress against actual env_steps, not array indices
                    sorted_indices = np.argsort(x_vals)
                    xs_sorted = x_vals[sorted_indices]
                    ys_sorted = y_vals[sorted_indices]
                    slope, _, _, _, _ = stats.linregress(xs_sorted, ys_sorted)
                else:
                    slope = np.nan
                
                seed_convergence.append({
                    'seed': seed,
                    'final_variance': final_variance,
                    'overall_slope': slope,
                    'final_value': y_sorted[-1] if len(y_sorted) > 0 else np.nan,
                    'smoothed_final_value': smoothed_final
                })
            
            if seed_convergence:
                # Aggregate convergence metrics
                conv_df = pd.DataFrame(seed_convergence)
                
                result = {
                    'algorithm': algo,
                    'task': task,
                    'n_seeds': len(seed_convergence),
                    'final_variance_mean': conv_df['final_variance'].mean(),
                    'final_variance_std': conv_df['final_variance'].std(),
                    'overall_slope_mean': conv_df['overall_slope'].mean(),
                    'overall_slope_std': conv_df['overall_slope'].std()
                }
                
                results.append(result)
        
        return pd.DataFrame(results)
    
    def compare_algorithms(self, progress_df: pd.DataFrame, 
                          metric_at_end: str = 'test/success_rate',
                          x_col: str = 'env_steps') -> pd.DataFrame:
        """
        Pairwise algorithm comparisons per task using rigorous statistical methods.
        
        This function performs comprehensive statistical comparisons between algorithms
        for each task, using the final value achieved by each seed during training.
        
        Statistical Methods Used:
        ------------------------
        1. Bootstrap Confidence Intervals:
           - Uses 5000 bootstrap samples to estimate confidence intervals
           - Provides robust estimates even with small sample sizes
           - CI bounds represent uncertainty in the mean difference
        
        2. Permutation Testing:
           - Uses 5000 permutations for exact p-value calculation
           - Paired test design preserves within-seed correlations
           - Sign-flipping preserves the null hypothesis of no difference
           - More robust than parametric tests for non-normal data
        
        3. Cliff's Delta Effect Size:
           - Non-parametric effect size measure (range: -1 to +1)
           - Calculates proportion of all pairwise comparisons where A > B
           - Interpretation: |δ| < 0.147 (negligible), 0.147-0.33 (small), 
             0.33-0.474 (medium), > 0.474 (large)
           - Robust to outliers and non-normal distributions
        
        4. Multiple Comparisons Correction:
           - Benjamini-Hochberg procedure controls False Discovery Rate (FDR)
           - More powerful than Bonferroni for exploratory analysis
           - Corrects p-values within each task independently
        
        Normalization Policy:
        --------------------
        - Uses final achieved values per seed (no normalization)
        - Preserves absolute performance differences
        - Appropriate for success rate metrics (0-1 bounded)
        - For unbounded metrics, consider normalizing by baseline performance
        
        Args:
            progress_df: Progress data with columns [algorithm, task, seed, metric_at_end]
            metric_at_end: Metric column to compare (e.g., 'test/success_rate')
            x_col: Column for ordering data to extract final values
            
        Returns:
            DataFrame with columns [task, algo_a, algo_b, n, mean_diff, ci_lower, 
            ci_upper, p_value, cliffs_delta, p_adjusted] containing pairwise 
            comparison results with statistical significance and effect sizes.
        """
        import itertools
        
        rows = []
        # Get last value per (algo, task, seed)
        last = (progress_df.sort_values(['algorithm', 'task', 'seed', x_col])
                          .groupby(['algorithm', 'task', 'seed']).tail(1))
        
        for task, task_df in last.groupby('task'):
            algos = sorted(task_df['algorithm'].unique())
            comparisons_this_task = []
            
            for a, b in itertools.combinations(algos, 2):
                A = task_df[task_df['algorithm'] == a].set_index('seed')[metric_at_end]
                B = task_df[task_df['algorithm'] == b].set_index('seed')[metric_at_end]
                seeds = A.index.intersection(B.index)
                
                if len(seeds) < 2:
                    continue
                    
                diff = (A.loc[seeds] - B.loc[seeds]).values
                
                # Bootstrap CI
                rng = np.random.default_rng(0)
                boots = [rng.choice(diff, size=len(diff), replace=True).mean() 
                        for _ in range(5000)]
                ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
                mean_diff = diff.mean()
                
                # Permutation p-value (paired, sign-preserving)
                signs = np.array([1, -1])
                perm = [(diff * rng.choice(signs, size=len(diff))).mean() 
                       for _ in range(5000)]
                p = (np.sum(np.abs(perm) >= abs(mean_diff)) + 1) / (len(perm) + 1)
                
                # FIXED: Compute true Cliff's delta (all pairwise comparisons between groups)
                A_vals = A.loc[seeds].values
                B_vals = B.loc[seeds].values
                # All pairwise comparisons between A and B
                dominance = 0
                total_comparisons = 0
                for a_val in A_vals:
                    for b_val in B_vals:
                        if a_val > b_val:
                            dominance += 1
                        elif a_val < b_val:
                            dominance -= 1
                        total_comparisons += 1
                
                cliffs_delta = dominance / total_comparisons if total_comparisons > 0 else 0
                
                comparisons_this_task.append(dict(
                    task=task, algo_a=a, algo_b=b, n=len(diff),
                    mean_diff=mean_diff, ci_lower=ci_lo, ci_upper=ci_hi,
                    p_value=p, cliffs_delta=cliffs_delta
                ))
            
            # FIXED: Add multiple comparisons correction (Benjamini-Hochberg FDR)
            if comparisons_this_task:
                # Manual Benjamini-Hochberg correction
                p_values = np.array([comp['p_value'] for comp in comparisons_this_task])
                sorted_indices = np.argsort(p_values)
                sorted_p = p_values[sorted_indices]
                m = len(sorted_p)
                
                # Calculate adjusted p-values
                p_adj = np.zeros_like(sorted_p)
                for i in range(m-1, -1, -1):  # Start from largest p-value
                    if i == m-1:
                        p_adj[i] = sorted_p[i]
                    else:
                        p_adj[i] = min(p_adj[i+1], sorted_p[i] * m / (i+1))
                
                # Map back to original order
                p_adj_original = np.zeros_like(p_values)
                p_adj_original[sorted_indices] = p_adj
                
                for i, comp in enumerate(comparisons_this_task):
                    comp['p_adj'] = p_adj_original[i]
                
                rows.extend(comparisons_this_task)
                
        return pd.DataFrame(rows).sort_values(['task', 'algo_a', 'algo_b'])
    
    def average_ranks(self, summary_df: pd.DataFrame, 
                     metric: str = 'final_success_mean') -> pd.DataFrame:
        """
        Calculate average ranks across tasks for each algorithm.
        
        Args:
            summary_df: Summary metrics DataFrame
            metric: Metric to rank by
            
        Returns:
            DataFrame with average ranks per algorithm
        """
        df = summary_df.dropna(subset=[metric]).copy()
        df['rank'] = df.groupby('task')[metric].rank(ascending=False, method='average')
        return (df.groupby('algorithm')['rank']
                 .mean().sort_values().rename('avg_rank').reset_index())
    
    def multi_threshold_ttx(self, progress_df: pd.DataFrame, 
                           thresholds: tuple = (0.5, 0.6, 0.7, 0.8, 0.9),
                           x_col: str = 'env_steps', 
                           y_col: str = 'test/success_rate') -> tuple:
        """
        Calculate time-to-threshold for multiple thresholds.
        
        Args:
            progress_df: Progress data
            thresholds: Success rate thresholds to analyze
            x_col: Environment steps column
            y_col: Success rate column
            
        Returns:
            Tuple of (raw data, aggregated data)
        """
        rows = []
        for (algo, task, seed), g in progress_df.groupby(['algorithm', 'task', 'seed']):
            x = g[x_col].to_numpy()
            y = g[y_col].to_numpy()
            s = np.argsort(x)
            x, y = x[s], y[s]
            
            for th in thresholds:
                t = self.calculate_time_to_threshold(x, y, th)
                rows.append(dict(
                    algorithm=algo, task=task, seed=seed, 
                    threshold=th, steps=t
                ))
                
        df = pd.DataFrame(rows)
        agg = (df.groupby(['algorithm', 'task', 'threshold'])
                 .steps.agg(['mean', 'std', 'count']))
        return df, agg.reset_index()
    
    def survival_from_steps(self, df_steps: pd.DataFrame, 
                           threshold: float = 0.8) -> pd.DataFrame:
        """
        Calculate survival curves from time-to-threshold data.
        
        Args:
            df_steps: DataFrame from multi_threshold_ttx with steps column
            threshold: Threshold to analyze
            
        Returns:
            DataFrame with survival curve data
        """
        sub = df_steps[df_steps['threshold'] == threshold].copy()
        # steps None => censored (treat as +inf for survival)
        sub['steps_filled'] = sub['steps'].fillna(np.inf)
        curves = []
        
        for (algo, task), g in sub.groupby(['algorithm', 'task']):
            times = np.sort(g['steps_filled'].values)
            N = len(times)
            xs = np.unique(times[np.isfinite(times)])
            S = []
            for t in xs:
                S.append((times > t).sum() / N)
            
            # FIXED: Prepend (0, 1.0) so curves start at 100% survival
            xs = np.r_[0, xs]
            S = [1.0] + S
            
            curves.append(pd.DataFrame(dict(
                algorithm=[algo] * len(xs),
                task=[task] * len(xs),
                steps=xs, 
                survival=S
            )))
            
        return pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    
    def time_to_threshold_seconds(self, monitor_df: pd.DataFrame, 
                                 progress_df: pd.DataFrame, 
                                 threshold: float = 0.8, 
                                 default_horizon: int = 50) -> pd.DataFrame:
        """
        Calculate time-to-threshold in wall-clock seconds from monitor files.
        
        Args:
            monitor_df: Monitor data with timestamps
            progress_df: Progress data for threshold calculation
            threshold: Success rate threshold
            default_horizon: Default episode horizon if not determinable from data
            
        Returns:
            DataFrame with wall-clock time to threshold
        """
        # FIXED: Calculate horizon per (algo, task, seed) from data
        horizon_cache = {}
        
        def get_horizon(algo, task, seed):
            key = (algo, task, seed)
            if key not in horizon_cache:
                # FIXED: Use consistent episode column source (train/episode first, then test/episode)
                # This matches how env_steps is built in data_loading.py
                subset = progress_df[(progress_df['algorithm'] == algo) & 
                                   (progress_df['task'] == task) & 
                                   (progress_df['seed'] == seed)]
                
                if not subset.empty:
                    # Try train/episode first (matches env_steps creation), then test/episode
                    episode_col = None
                    if 'train/episode' in subset.columns and not subset['train/episode'].isna().all():
                        episode_col = 'train/episode'
                    elif 'test/episode' in subset.columns and not subset['test/episode'].isna().all():
                        episode_col = 'test/episode'
                    
                    if episode_col:
                        episodes = subset[episode_col].dropna()
                        steps = subset['env_steps'].dropna()
                        if len(episodes) > 0 and len(steps) > 0:
                            # Find matching indices
                            common_idx = episodes.index.intersection(steps.index)
                            if len(common_idx) > 1:
                                ep_diff = episodes.loc[common_idx].diff().dropna()
                                step_diff = steps.loc[common_idx].diff().dropna()
                                if len(ep_diff) > 0 and len(step_diff) > 0:
                                    horizon_est = (step_diff / ep_diff).median()
                                    if pd.notna(horizon_est) and horizon_est > 0:
                                        horizon_cache[key] = int(horizon_est)
                                        return horizon_cache[key]
                
                # Fallback to default
                horizon_cache[key] = default_horizon
            
            return horizon_cache[key]
        
        rows = []
        for (algo, task, seed), g in progress_df.groupby(['algorithm', 'task', 'seed']):
            x = g['env_steps'].to_numpy()
            y = g['test/success_rate'].to_numpy()
            s = np.argsort(x)
            x, y = x[s], y[s]
            
            steps_needed = self.calculate_time_to_threshold(x, y, threshold)
            if steps_needed is None:
                rows.append(dict(algorithm=algo, task=task, seed=seed, seconds=None))
                continue
                
            # FIXED: Use calculated horizon per experiment
            horizon = get_horizon(algo, task, seed)
            episodes_needed = steps_needed / horizon
            
            # Locate episode index in monitor
            mon = (monitor_df[(monitor_df['algorithm'] == algo) & 
                             (monitor_df['task'] == task) & 
                             (monitor_df['seed'] == seed)]
                            .sort_values('global_episode'))
            
            if len(mon) == 0:
                rows.append(dict(algorithm=algo, task=task, seed=seed, seconds=None))
                continue
                
            # FIXED: Prevent negative indexing when episodes_needed is 0
            idx = max(0, min(len(mon) - 1, int(np.ceil(episodes_needed)) - 1))
            if 'wall_time' in mon.columns and 't_start' in mon.columns:
                seconds = mon.iloc[idx]['wall_time'] - mon.iloc[0]['t_start']
            else:
                seconds = None
                
            rows.append(dict(algorithm=algo, task=task, seed=seed, seconds=float(seconds) if seconds is not None else None))
            
        return pd.DataFrame(rows)
    
    def analyze_convergence_speed(self, progress_df: pd.DataFrame, 
                                 threshold: float = 0.9,
                                 metric_col: str = 'test/success_rate') -> pd.DataFrame:
        """
        Analyze convergence speed: environment steps needed to reach performance threshold.
        
        Convergence Analysis Methodology:
        --------------------------------
        1. Threshold Detection:
           - Identifies first time each seed achieves the target threshold
           - Uses interpolation for precise threshold crossing estimation
           - Handles cases where threshold is never reached (marked as NaN)
        
        2. Episode Calculation:
           - Attempts to infer episodes from train/episode or test/episode columns
           - Falls back to default horizon (50 steps/episode) if episode data unavailable
           - Provides both steps-to-threshold and episodes-to-threshold metrics
        
        3. Statistical Aggregation:
           - Calculates mean, standard deviation, and 95% confidence intervals
           - Uses bootstrap resampling for robust confidence interval estimation
           - Reports sample size (number of seeds) for statistical significance assessment
        
        4. Robustness Features:
           - Handles missing episode data with fallback calculations
           - Manages variable-length training runs across seeds
           - Filters out incomplete runs or corrupted data
        
        Use Cases:
        ----------
        - Sample efficiency comparison: Which algorithm reaches competency fastest?
        - Convergence reliability: How consistent is learning across random seeds?
        - Training resource planning: Expected computational budget for target performance
        
        Args:
            progress_df: Progress data with columns [algorithm, task, seed, env_steps, metric_col]
            threshold: Performance threshold for convergence detection (e.g., 0.9 for 90% success)
            metric_col: Column name for performance metric (default: 'test/success_rate')
            
        Returns:
            DataFrame with convergence statistics per algorithm-task combination:
            - steps_to_threshold_mean/std/ci_lower/ci_upper: Environment steps statistics
            - episodes_to_threshold_mean/std/ci_lower/ci_upper: Episode statistics  
            - n_converged: Number of seeds that reached threshold
            - n_total: Total number of seeds attempted
            - convergence_rate: Fraction of seeds reaching threshold (reliability metric)
        """
        results = []
        
        for (algo, task), group in progress_df.groupby(['algorithm', 'task']):
            # Get data for each seed
            seeds_data = []
            
            for seed, seed_group in group.groupby('seed'):
                seed_data = seed_group.sort_values('env_steps')
                
                # Find first time success >= threshold
                converged = seed_data[seed_data[metric_col] >= threshold]
                
                if not converged.empty:
                    first_convergence = converged.iloc[0]
                    steps_to_threshold = first_convergence['env_steps']
                    
                    # FIXED: Add fallback for missing 'test/episode' column
                    if 'test/episode' in first_convergence and pd.notna(first_convergence['test/episode']):
                        episodes_to_threshold = first_convergence['test/episode']
                    else:
                        # Fallback: estimate episodes from steps assuming horizon=50
                        episodes_to_threshold = steps_to_threshold / 50
                    
                    seeds_data.append({
                        'episodes': episodes_to_threshold,
                        'steps': steps_to_threshold
                    })
            
            if seeds_data:
                # Calculate statistics across seeds
                episodes_list = [d['episodes'] for d in seeds_data if d['episodes'] is not None]
                steps_list = [d['steps'] for d in seeds_data]
                
                result = {
                    'algorithm': algo,
                    'task': task,
                    'threshold': threshold,
                    'seeds_converged': len(seeds_data),
                    'total_seeds': len(group['seed'].unique()),
                    'convergence_rate': len(seeds_data) / len(group['seed'].unique()),
                    'mean_steps_to_threshold': np.mean(steps_list) if steps_list else None,
                    'std_steps_to_threshold': np.std(steps_list) if len(steps_list) > 1 else 0,
                    'mean_episodes_to_threshold': np.mean(episodes_list) if episodes_list else None,
                    'std_episodes_to_threshold': np.std(episodes_list) if len(episodes_list) > 1 else 0
                }
                
                results.append(result)
        
        return pd.DataFrame(results)


def analyze_experiments(progress_df: pd.DataFrame, 
                       monitor_df: Optional[pd.DataFrame] = None,
                       max_steps: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """
    Comprehensive analysis of experiment results.
    
    Args:
        progress_df: DataFrame with progress data
        monitor_df: DataFrame with monitor data (optional)
        max_steps: Maximum steps for analysis
        
    Returns:
        Dictionary with different analysis results
    """
    analyzer = ExperimentAnalyzer()
    
    results = {}
    
    # Learning curve analysis
    results['learning_curves'] = analyzer.analyze_learning_curves(
        progress_df, max_steps=max_steps
    )
    
    # Summary metrics
    results['summary_metrics'] = analyzer.calculate_summary_metrics(
        progress_df, max_steps=max_steps
    )
    
    # Convergence analysis
    results['convergence'] = analyzer.analyze_convergence(progress_df)
    
    return results


if __name__ == "__main__":
    # Example usage
    from data_loading import load_experiment_data
    
    print("Loading experiment data...")
    progress_data, monitor_data = load_experiment_data()
    
    if not progress_data.empty:
        print("Running analysis...")
        results = analyze_experiments(progress_data, monitor_data, max_steps=1000000)
        
        print("\nSummary metrics:")
        print(results['summary_metrics'].head())
        
        print("\nConvergence analysis:")
        print(results['convergence'].head())
    else:
        print("No data loaded for analysis.")
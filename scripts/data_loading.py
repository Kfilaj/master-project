"""
Data loading utilities for analyzing RL experiment results.

This module provides functions to parse progress.csv and monitor.csv files
from experiment logs and convert them into pandas DataFrames for analysis.
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
from pathlib import Path


class ExperimentDataLoader:
    """Class for loading and processing experiment data from log files."""
    
    def __init__(self, logs_base_path: str = "/home/klevisfilaj/thesis/logs"):
        """
        Initialize the data loader.
        
        Args:
            logs_base_path: Base path to the logs directory
        """
        self.logs_base_path = Path(logs_base_path)
        self.algorithms = ["ddpg", "her_ddpg", "her_sac", "her_td3"]
        self.main_tasks = ["ECMReach-v0", "NeedleReach-v0"]  # 5 seeds each
        self.other_tasks = [
            "BiPegTransfer-v0", "GauzeRetrieve-v0", "MisOrient-v0", 
            "NeedlePick-v0", "NeedleRegrasp-v0", "PegTransfer-v0", "StaticTrack-v0"
        ]  # 1 seed each
    
    def get_available_experiments(self) -> Dict[str, Dict[str, List[int]]]:
        """
        Scan the logs directory to find available experiments.
        
        Returns:
            Dictionary mapping {algorithm: {task: [list_of_seeds]}}
        """
        experiments = {}
        
        for algo in self.algorithms:
            algo_path = self.logs_base_path / algo
            if not algo_path.exists():
                continue
                
            experiments[algo] = {}
            
            # Check all possible tasks
            all_tasks = self.main_tasks + self.other_tasks
            for task in all_tasks:
                task_path = algo_path / task
                if not task_path.exists():
                    continue
                    
                # Find available seeds
                seeds = []
                for item in task_path.iterdir():
                    if item.is_dir() and item.name.startswith("seed_"):
                        try:
                            seed_num = int(item.name.split("_")[1])
                            seeds.append(seed_num)
                        except ValueError:
                            continue
                
                if seeds:
                    experiments[algo][task] = sorted(seeds)
        
        return experiments
    
    def load_progress_data(self, algo: str, task: str, seed: int) -> Optional[pd.DataFrame]:
        """
        Load progress.csv file for a specific experiment.
        
        Args:
            algo: Algorithm name (e.g., 'her_ddpg')
            task: Task name (e.g., 'ECMReach-v0')
            seed: Seed number
            
        Returns:
            DataFrame with progress data or None if file doesn't exist
        """
        progress_path = self.logs_base_path / algo / task / f"seed_{seed}" / "progress.csv"
        
        if not progress_path.exists():
            warnings.warn(f"Progress file not found: {progress_path}")
            return None
        
        try:
            df = pd.read_csv(progress_path)
            
            # Add metadata columns
            df['algorithm'] = algo
            df['task'] = task
            df['seed'] = seed
            
            # Calculate environment steps from episodes
            # Try to get horizon from params, default to 50
            params = self.load_params(algo, task, seed)
            if params and 'max_episode_steps' in params:
                horizon = params['max_episode_steps']
            else:
                horizon = 50  # Default horizon for SurRoL tasks
            
            if 'train/episode' in df.columns:
                df['env_steps'] = df['train/episode'] * horizon
            elif 'episodes' in df.columns:
                df['env_steps'] = df['episodes'] * horizon
            else:
                # Fallback: use epoch * some estimate
                df['env_steps'] = df['epoch'] * 1000 if 'epoch' in df.columns else np.arange(len(df)) * 1000
                warnings.warn(f"Could not find episode column in {progress_path}, using fallback")
            
            return df
            
        except Exception as e:
            warnings.warn(f"Error loading progress file {progress_path}: {e}")
            return None
    
    def load_monitor_data(self, algo: str, task: str, seed: int) -> Optional[pd.DataFrame]:
        """
        Load monitor.csv files for a specific experiment.
        
        Args:
            algo: Algorithm name
            task: Task name  
            seed: Seed number
            
        Returns:
            Combined DataFrame with monitor data or None if files don't exist
        """
        seed_path = self.logs_base_path / algo / task / f"seed_{seed}"
        monitor_files = list(seed_path.glob("*.monitor.csv"))
        
        if not monitor_files:
            warnings.warn(f"No monitor files found in: {seed_path}")
            return None
        
        all_monitor_data = []
        global_episode = 0
        
        for monitor_file in sorted(monitor_files):  # Sort for consistent ordering
            try:
                # Parse metadata from first line
                with open(monitor_file, 'r') as f:
                    first_line = f.readline().strip()
                
                # FIXED: Add comma count sniff for header detection
                if first_line.startswith('#'):
                    try:
                        meta = json.loads(first_line[2:])  # Remove '# '
                        t_start = meta.get('t_start', 0)
                        skip_rows = 1  # Skip metadata line
                        comma_count = 0  # FIXED: Initialize comma_count for metadata case
                    except (json.JSONDecodeError, KeyError):
                        t_start = 0
                        skip_rows = 1
                        comma_count = 0  # FIXED: Initialize comma_count for error case
                        warnings.warn(f"Could not parse metadata from {monitor_file}")
                else:
                    t_start = 0
                    # Check if first line looks like CSV header (count commas)
                    comma_count = first_line.count(',')
                    if comma_count >= 2 and ('reward' in first_line.lower() or 'r' in first_line):
                        skip_rows = 1  # Skip header row
                    else:
                        skip_rows = 0  # No header to skip
                
                # Read the monitor file with appropriate skip_rows
                # FIXED: Use safer CSV reading with explicit column selection
                if skip_rows == 1 and comma_count >= 2:
                    # Has header - respect it
                    df = pd.read_csv(monitor_file, skiprows=skip_rows)
                    # Try to standardize column names if they look like r,l,t
                    if len(df.columns) >= 3:
                        if df.columns[0] in ['r', 'reward'] and df.columns[1] in ['l', 'length', 'episode_length']:
                            df.columns = ['reward', 'episode_length', 'time'] + list(df.columns[3:])
                        else:
                            # Force rename first 3 columns
                            new_cols = ['reward', 'episode_length', 'time'] + list(df.columns[3:])
                            df.columns = new_cols[:len(df.columns)]
                else:
                    # No header - use explicit column specification
                    df = pd.read_csv(monitor_file, skiprows=skip_rows, usecols=[0,1,2], 
                                   names=['reward','episode_length','time'], header=None)
                
                # Add metadata
                df['algorithm'] = algo
                df['task'] = task
                df['seed'] = seed
                df['monitor_file'] = monitor_file.name
                df['t_start'] = t_start
                df['wall_time'] = t_start + df['time']
                
                # Calculate success - make configurable for different reward schemes
                # Option 1: 0 on success, negative on failure (default)
                df['success_v1'] = (df['reward'] >= 0).astype(int)
                # Option 2: > -50 threshold (original heuristic)
                df['success_v2'] = (df['reward'] > -50).astype(int)
                # Use v1 by default, can be switched via config
                df['success'] = df['success_v1']
                
                # Add global episode numbering
                df['global_episode'] = global_episode + np.arange(len(df))
                df['local_episode'] = np.arange(len(df))
                global_episode += len(df)
                
                all_monitor_data.append(df)
                
            except Exception as e:
                warnings.warn(f"Error loading monitor file {monitor_file}: {e}")
                continue
        
        if all_monitor_data:
            return pd.concat(all_monitor_data, ignore_index=True)
        else:
            return None
    
    def load_params(self, algo: str, task: str, seed: int) -> Optional[Dict]:
        """
        Load parameters from params.json file.
        
        Args:
            algo: Algorithm name
            task: Task name
            seed: Seed number
            
        Returns:
            Dictionary with parameters or None if file doesn't exist
        """
        params_path = self.logs_base_path / algo / task / f"seed_{seed}" / "params.json"
        
        if not params_path.exists():
            warnings.warn(f"Params file not found: {params_path}")
            return None
        
        try:
            with open(params_path, 'r') as f:
                params = json.load(f)
            
            # Add metadata
            params['algorithm'] = algo
            params['task'] = task
            params['seed'] = seed
            
            return params
            
        except Exception as e:
            warnings.warn(f"Error loading params file {params_path}: {e}")
            return None
    
    def load_all_progress_data(self, algorithms: Optional[List[str]] = None, 
                             tasks: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load progress data for all specified algorithms and tasks.
        
        Args:
            algorithms: List of algorithms to load (default: all available)
            tasks: List of tasks to load (default: all available)
            
        Returns:
            Combined DataFrame with all progress data
        """
        if algorithms is None:
            algorithms = self.algorithms
        if tasks is None:
            tasks = self.main_tasks + self.other_tasks
        
        all_data = []
        experiments = self.get_available_experiments()
        
        for algo in algorithms:
            if algo not in experiments:
                continue
                
            for task in tasks:
                if task not in experiments[algo]:
                    continue
                    
                for seed in experiments[algo][task]:
                    progress_df = self.load_progress_data(algo, task, seed)
                    if progress_df is not None:
                        all_data.append(progress_df)
        
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        else:
            return pd.DataFrame()
    
    def load_all_monitor_data(self, algorithms: Optional[List[str]] = None,
                            tasks: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load monitor data for all specified algorithms and tasks.
        
        Args:
            algorithms: List of algorithms to load (default: all available)
            tasks: List of tasks to load (default: all available)
            
        Returns:
            Combined DataFrame with all monitor data
        """
        if algorithms is None:
            algorithms = self.algorithms
        if tasks is None:
            tasks = self.main_tasks + self.other_tasks
        
        all_data = []
        experiments = self.get_available_experiments()
        
        for algo in algorithms:
            if algo not in experiments:
                continue
                
            for task in tasks:
                if task not in experiments[algo]:
                    continue
                    
                for seed in experiments[algo][task]:
                    monitor_df = self.load_monitor_data(algo, task, seed)
                    if monitor_df is not None:
                        all_data.append(monitor_df)
        
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        else:
            return pd.DataFrame()
    
    def get_experiment_summary(self) -> pd.DataFrame:
        """
        Get a summary of all available experiments.
        
        Returns:
            DataFrame with experiment summary information
        """
        experiments = self.get_available_experiments()
        summary_data = []
        
        for algo, tasks in experiments.items():
            for task, seeds in tasks.items():
                summary_data.append({
                    'algorithm': algo,
                    'task': task,
                    'num_seeds': len(seeds),
                    'seeds': sorted(seeds),
                    'is_main_task': task in self.main_tasks
                })
        
        return pd.DataFrame(summary_data)


def load_experiment_data(logs_path: str = "/home/klevisfilaj/thesis/logs", 
                        algorithms: Optional[List[str]] = None,
                        tasks: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load all experiment data.
    
    Args:
        logs_path: Path to logs directory
        algorithms: List of algorithms to load
        tasks: List of tasks to load
        
    Returns:
        Tuple of (progress_data, monitor_data) DataFrames
    """
    loader = ExperimentDataLoader(logs_path)
    
    progress_data = loader.load_all_progress_data(algorithms, tasks)
    monitor_data = loader.load_all_monitor_data(algorithms, tasks)
    
    return progress_data, monitor_data


if __name__ == "__main__":
    # Example usage
    loader = ExperimentDataLoader()
    
    print("Available experiments:")
    summary = loader.get_experiment_summary()
    print(summary)
    
    print("\nLoading sample data...")
    progress_data, monitor_data = load_experiment_data()
    
    print(f"Progress data shape: {progress_data.shape}")
    print(f"Monitor data shape: {monitor_data.shape}")
    
    if not progress_data.empty:
        print("\nProgress data columns:")
        print(progress_data.columns.tolist())
        
    if not monitor_data.empty:
        print("\nMonitor data columns:")
        print(monitor_data.columns.tolist())
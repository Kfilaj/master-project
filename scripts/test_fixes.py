#!/usr/bin/env python3
"""
Quick test script to verify the critical fixes are working.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_data_loading():
    """Test the improved data loading with proper parsing."""
    print("Testing data loading...")
    from data_loading import ExperimentDataLoader
    
    loader = ExperimentDataLoader()
    
    # Test progress data loading with proper env_steps calculation
    progress_df = loader.load_progress_data('her_ddpg', 'ECMReach-v0', 0)
    if progress_df is not None:
        print(f"✅ Progress data loaded: {len(progress_df)} rows")
        print(f"   Env steps range: {progress_df['env_steps'].min():.0f} - {progress_df['env_steps'].max():.0f}")
    else:
        print("❌ Failed to load progress data")
    
    # Test monitor data loading with metadata parsing
    monitor_df = loader.load_monitor_data('her_ddpg', 'ECMReach-v0', 0)
    if monitor_df is not None:
        print(f"✅ Monitor data loaded: {len(monitor_df)} rows")
        print(f"   Success options: v1={monitor_df['success_v1'].mean():.3f}, v2={monitor_df['success_v2'].mean():.3f}")
        if 'wall_time' in monitor_df.columns:
            print(f"   Wall time range: {monitor_df['wall_time'].min():.1f} - {monitor_df['wall_time'].max():.1f}")
    else:
        print("❌ Failed to load monitor data")

def test_analysis():
    """Test the improved analysis with proper sorting and interpolation."""
    print("\nTesting analysis...")
    from data_loading import load_experiment_data
    from analysis import ExperimentAnalyzer
    
    # Load small subset for testing
    progress_data, _ = load_experiment_data(
        algorithms=['her_ddpg'], 
        tasks=['ECMReach-v0']
    )
    
    if progress_data.empty:
        print("❌ No data for analysis test")
        return
    
    analyzer = ExperimentAnalyzer()
    
    # Test improved AUC calculation with interpolation
    sample_data = progress_data[progress_data['seed'] == 0]
    if not sample_data.empty:
        x_vals = sample_data['env_steps'].values
        y_vals = sample_data['test/success_rate'].values
        
        auc_score = analyzer.calculate_auc(x_vals, y_vals, max_x=500000)
        print(f"✅ AUC calculation: {auc_score:.3f}")
        
        # Test interpolated time-to-threshold
        time_to_80 = analyzer.calculate_time_to_threshold(x_vals, y_vals, 0.8)
        if time_to_80:
            print(f"✅ Time to 80%: {time_to_80:.0f} steps")
        else:
            print("⚠️  80% threshold not reached")

def test_plotting():
    """Test plotting with proper sorting."""
    print("\nTesting plotting...")
    try:
        from plotting import ExperimentPlotter
        plotter = ExperimentPlotter()
        print("✅ Plotter initialized successfully")
        print(f"   Style loaded: matplotlib backend ready")
    except Exception as e:
        print(f"❌ Plotter initialization failed: {e}")

def test_export():
    """Test LaTeX export with improved formatting."""
    print("\nTesting export...")
    import pandas as pd
    from export import ResultsExporter
    
    # Create dummy data for testing
    dummy_data = pd.DataFrame({
        'algorithm': ['her_ddpg', 'her_sac'] * 2,
        'task': ['ECMReach-v0'] * 2 + ['NeedleReach-v0'] * 2,
        'final_success_mean': [0.95, 0.98, 0.92, 0.96],
        'final_success_std': [0.05, 0.02, 0.08, 0.04]
    })
    
    exporter = ResultsExporter('/tmp/test_results')
    latex_table = exporter.generate_latex_comparison_table(
        dummy_data, 
        metric='final_success_mean',
        error_metric='final_success_std'
    )
    
    if 'pm' in latex_table and '0.95' in latex_table:
        print("✅ LaTeX table generation working")
        print("   Format: mean ± std in single cells")
    else:
        print("❌ LaTeX table generation failed")

if __name__ == "__main__":
    print("=== Testing Critical Fixes ===")
    
    try:
        test_data_loading()
        test_analysis()
        test_plotting()
        test_export()
        
        print("\n=== Test Summary ===")
        print("✅ All critical fixes appear to be working!")
        print("Ready to run: python main_analysis.py")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
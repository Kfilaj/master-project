#!/usr/bin/env python3
"""
Comparison analysis between NeedlePick with and without demonstrations
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_analyze_data():
    """Load and analyze both datasets"""
    
    # Load demonstration-based training data
    demo_data = pd.read_csv('/home/klevisfilaj/logs/hertd3/NeedlePick-demo1e5_0/progress.csv')
    demo_data['method'] = 'With Demonstrations'
    
    # Load standard training data
    standard_data = pd.read_csv('/home/klevisfilaj/COMP0247_MSc_Project_Report/logs/her_td3/NeedlePick-v0/seed_0/progress.csv')
    standard_data['method'] = 'Without Demonstrations'
    
    return demo_data, standard_data

def create_comparison_plots(demo_data, standard_data):
    """Create comprehensive comparison plots"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('NeedlePick Task: Demonstration vs Standard Training Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Success Rate Comparison
    axes[0, 0].plot(demo_data['epoch'], demo_data['test/success_rate'], 'b-', linewidth=2, label='With Demonstrations', marker='o', markersize=4)
    axes[0, 0].plot(standard_data['epoch'], standard_data['test/success_rate'], 'r-', linewidth=2, label='Without Demonstrations', marker='s', markersize=4)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Test Success Rate')
    axes[0, 0].set_title('Learning Curves: Test Success Rate')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1)
    
    # Plot 2: Training Success Rate Comparison
    axes[0, 1].plot(demo_data['epoch'], demo_data['train/success_rate'], 'b-', linewidth=2, label='With Demonstrations', marker='o', markersize=4)
    axes[0, 1].plot(standard_data['epoch'], standard_data['train/success_rate'], 'r-', linewidth=2, label='Without Demonstrations', marker='s', markersize=4)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Training Success Rate')
    axes[0, 1].set_title('Learning Curves: Training Success Rate')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 0.2)
    
    # Plot 3: Q-Value Comparison
    axes[1, 0].plot(demo_data['epoch'], demo_data['test/mean_Q'], 'b-', linewidth=2, label='With Demonstrations', marker='o', markersize=4)
    axes[1, 0].plot(standard_data['epoch'], standard_data['test/mean_Q'], 'r-', linewidth=2, label='Without Demonstrations', marker='s', markersize=4)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Mean Q-Value')
    axes[1, 0].set_title('Q-Value Evolution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Episode Count Comparison
    axes[1, 1].plot(demo_data['epoch'], demo_data['test/episode'], 'b-', linewidth=2, label='With Demonstrations (Test)', marker='o', markersize=4)
    axes[1, 1].plot(demo_data['epoch'], demo_data['train/episode'], 'b--', linewidth=2, label='With Demonstrations (Train)', marker='o', markersize=3)
    axes[1, 1].plot(standard_data['epoch'], standard_data['test/episode'], 'r-', linewidth=2, label='Without Demonstrations (Test)', marker='s', markersize=4)
    axes[1, 1].plot(standard_data['epoch'], standard_data['train/episode'], 'r--', linewidth=2, label='Without Demonstrations (Train)', marker='s', markersize=3)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Episode Count')
    axes[1, 1].set_title('Training Progress: Episode Count')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/klevisfilaj/needlepick_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('/home/klevisfilaj/needlepick_comparison.pdf', bbox_inches='tight')
    
    return fig

def generate_summary_statistics(demo_data, standard_data):
    """Generate summary statistics for both methods"""
    
    print("=" * 80)
    print("NEEDLEPICK TASK COMPARISON: DEMONSTRATIONS vs STANDARD TRAINING")
    print("=" * 80)
    
    print("\n📊 EXPERIMENT OVERVIEW:")
    print(f"• With Demonstrations: {len(demo_data)} epochs")
    print(f"• Without Demonstrations: {len(standard_data)} epochs")
    
    print("\n🎯 FINAL PERFORMANCE:")
    demo_final = demo_data.iloc[-1]
    standard_final = standard_data.iloc[-1]
    
    print(f"• With Demonstrations - Final Test Success Rate: {demo_final['test/success_rate']:.1%}")
    print(f"• Without Demonstrations - Final Test Success Rate: {standard_final['test/success_rate']:.1%}")
    
    print(f"• With Demonstrations - Final Training Success Rate: {demo_final['train/success_rate']:.1%}")
    print(f"• Without Demonstrations - Final Training Success Rate: {standard_final['train/success_rate']:.1%}")
    
    print("\n📈 LEARNING PROGRESS:")
    demo_max_success = demo_data['test/success_rate'].max()
    standard_max_success = standard_data['test/success_rate'].max()
    
    print(f"• With Demonstrations - Peak Test Success Rate: {demo_max_success:.1%}")
    print(f"• Without Demonstrations - Peak Test Success Rate: {standard_max_success:.1%}")
    
    # Find when demo method first achieved significant success
    first_success_epoch = demo_data[demo_data['test/success_rate'] > 0.1]['epoch'].iloc[0] if len(demo_data[demo_data['test/success_rate'] > 0.1]) > 0 else None
    if first_success_epoch is not None:
        print(f"• With Demonstrations - First significant success (>10%): Epoch {first_success_epoch}")
    
    print("\n🔄 Q-VALUE ANALYSIS:")
    print(f"• With Demonstrations - Final Mean Q: {demo_final['test/mean_Q']:.2f}")
    print(f"• Without Demonstrations - Final Mean Q: {standard_final['test/mean_Q']:.2f}")
    
    print("\n💡 KEY INSIGHTS:")
    if demo_final['test/success_rate'] > standard_final['test/success_rate']:
        improvement = (demo_final['test/success_rate'] - standard_final['test/success_rate']) * 100
        print(f"• Demonstrations provide {improvement:.1f} percentage point improvement in success rate")
    
    if len(demo_data) > len(standard_data):
        print(f"• Demonstration experiment ran {len(demo_data) - len(standard_data)} epochs longer")
        print("• Standard training may have been stopped early due to lack of progress")
    
    # Convergence analysis
    demo_recent_success = demo_data.tail(5)['test/success_rate'].mean()
    print(f"• With Demonstrations - Average success rate (last 5 epochs): {demo_recent_success:.1%}")
    
    if demo_data['test/success_rate'].std() > 0.1:
        print("• With Demonstrations shows high variance in success rate - still learning")
    else:
        print("• With Demonstrations shows stable performance")
    
    print("\n" + "=" * 80)

def create_detailed_success_rate_plot(demo_data, standard_data):
    """Create a focused plot on success rate evolution"""
    
    plt.figure(figsize=(12, 8))
    
    # Plot with error bars showing variance
    plt.plot(demo_data['epoch'], demo_data['test/success_rate'], 'b-', linewidth=3, 
             label='With Demonstrations', marker='o', markersize=6, alpha=0.8)
    plt.plot(standard_data['epoch'], standard_data['test/success_rate'], 'r-', linewidth=3, 
             label='Without Demonstrations', marker='s', markersize=6, alpha=0.8)
    
    # Add trend lines
    if len(demo_data) > 10:
        z = np.polyfit(demo_data['epoch'].tail(20), demo_data['test/success_rate'].tail(20), 1)
        p = np.poly1d(z)
        plt.plot(demo_data['epoch'].tail(20), p(demo_data['epoch'].tail(20)), 'b--', alpha=0.5, linewidth=2, label='Demo Trend')
    
    plt.xlabel('Training Epoch', fontsize=12)
    plt.ylabel('Test Success Rate', fontsize=12)
    plt.title('NeedlePick Task: Learning Progress Comparison\n(Demonstration-based vs Standard HER-TD3)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    
    # Add annotations
    final_demo_success = demo_data['test/success_rate'].iloc[-1]
    plt.annotate(f'Final: {final_demo_success:.1%}', 
                xy=(demo_data['epoch'].iloc[-1], final_demo_success),
                xytext=(demo_data['epoch'].iloc[-1] - 10, final_demo_success + 0.1),
                arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7),
                fontsize=10, color='blue')
    
    plt.tight_layout()
    plt.savefig('/home/klevisfilaj/needlepick_success_rate_detailed.png', dpi=300, bbox_inches='tight')
    plt.savefig('/home/klevisfilaj/needlepick_success_rate_detailed.pdf', bbox_inches='tight')
    
    return plt.gcf()

def main():
    """Main analysis function"""
    
    # Load data
    demo_data, standard_data = load_and_analyze_data()
    
    # Generate summary statistics
    generate_summary_statistics(demo_data, standard_data)
    
    # Create comparison plots
    fig1 = create_comparison_plots(demo_data, standard_data)
    
    # Create detailed success rate plot
    fig2 = create_detailed_success_rate_plot(demo_data, standard_data)
    
    print(f"\n📊 Plots saved:")
    print(f"• Comprehensive comparison: needlepick_comparison.png/pdf")
    print(f"• Detailed success rate: needlepick_success_rate_detailed.png/pdf")
    
    plt.show()

if __name__ == "__main__":
    main()
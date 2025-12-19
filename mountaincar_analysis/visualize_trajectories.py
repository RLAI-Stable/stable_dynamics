#!/usr/bin/env python3
"""Visualize Mountain Car rollout trajectories"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

def visualize_trajectories(results_dir="../mountaincar-cache/results", output_dir="output"):
    """Generate trajectory visualizations from evaluation results"""
    
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Find stable and baseline predictions
    stable_files = sorted(results_dir.glob("prediction-*stable*.npy"))
    baseline_files = sorted(results_dir.glob("prediction-*baseline*.npy"))
    
    if not stable_files:
        print("No stable model predictions found!")
        return
    
    # Get most recent
    stable_open = stable_files[-1]
    stable_closed = results_dir / stable_open.name.replace("prediction-", "prediction-closed-")
    
    baseline_open = baseline_files[-1] if baseline_files else None
    baseline_closed = results_dir / baseline_open.name.replace("prediction-", "prediction-closed-") if baseline_open else None
    
    # Load ground truth
    gt = np.load("../mountaincar-cache/mc-physics-rollout.npy")
    pred_stable_open = np.load(stable_open)
    
    timestep = 1.0  # Gymnasium uses dt=1.0
    time = np.arange(len(gt)) * timestep
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    
    # Position plot
    axes[0].plot(time, gt[:, 0, 0], 'b-', label='Ground Truth', linewidth=3, zorder=10)
    axes[0].plot(time, pred_stable_open[:, 0, 0], 'r--', label='Stable Model (Open-loop)', linewidth=2, alpha=0.8)
    
    if stable_closed.exists():
        pred_stable_closed = np.load(stable_closed)
        axes[0].plot(time, pred_stable_closed[:, 0, 0], 'r:', label='Stable Model (Closed-loop)', linewidth=2, alpha=0.7)
    
    if baseline_open and baseline_open.exists():
        pred_baseline_open = np.load(baseline_open)
        axes[0].plot(time, pred_baseline_open[:, 0, 0], 'm--', label='Baseline Model (Open-loop)', linewidth=2, alpha=0.8)
        
        if baseline_closed and baseline_closed.exists():
            pred_baseline_closed = np.load(baseline_closed)
            axes[0].plot(time, pred_baseline_closed[:, 0, 0], 'm:', label='Baseline Model (Closed-loop)', linewidth=2, alpha=0.7)
    
    axes[0].axhline(0.45, color='gold', linestyle='--', linewidth=2.5, alpha=0.8, label='Goal', zorder=5)
    axes[0].axhline(-1.2, color='gray', linestyle=':', alpha=0.4)
    axes[0].axhline(0.6, color='gray', linestyle=':', alpha=0.4)
    axes[0].set_ylabel('Position', fontsize=13)
    axes[0].set_title(f'Mountain Car Rollout Comparison ({len(gt)} steps)', fontsize=15, fontweight='bold')
    axes[0].legend(fontsize=10, loc='best', ncol=2)
    axes[0].grid(True, alpha=0.3)
    
    # Velocity plot
    axes[1].plot(time, gt[:, 0, 1], 'b-', label='Ground Truth', linewidth=3, zorder=10)
    axes[1].plot(time, pred_stable_open[:, 0, 1], 'r--', label='Stable Model (Open-loop)', linewidth=2, alpha=0.8)
    
    if stable_closed.exists():
        axes[1].plot(time, pred_stable_closed[:, 0, 1], 'r:', label='Stable Model (Closed-loop)', linewidth=2, alpha=0.7)
    
    if baseline_open and baseline_open.exists():
        axes[1].plot(time, pred_baseline_open[:, 0, 1], 'm--', label='Baseline Model (Open-loop)', linewidth=2, alpha=0.8)
        
        if baseline_closed and baseline_closed.exists():
            axes[1].plot(time, pred_baseline_closed[:, 0, 1], 'm:', label='Baseline Model (Closed-loop)', linewidth=2, alpha=0.7)
    
    axes[1].axhline(-0.07, color='gray', linestyle=':', alpha=0.4)
    axes[1].axhline(0.07, color='gray', linestyle=':', alpha=0.4)
    axes[1].set_xlabel('Time Steps', fontsize=13)
    axes[1].set_ylabel('Velocity', fontsize=13)
    axes[1].legend(fontsize=10, loc='best', ncol=2)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / 'trajectory_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved trajectory visualization to {output_path}")
    
    # Print summary
    print(f"\n📊 Trajectory Summary:")
    print(f"   Position range: [{gt[:, 0, 0].min():.3f}, {gt[:, 0, 0].max():.3f}]")
    print(f"   Velocity range: [{gt[:, 0, 1].min():.3f}, {gt[:, 0, 1].max():.3f}]")
    print(f"   Goal reached: {'✅ Yes' if gt[:, 0, 0].max() > 0.45 else '❌ No'}")

if __name__ == "__main__":
    visualize_trajectories()

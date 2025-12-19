#!/usr/bin/env python3
"""
Animate Mountain Car trajectories comparing baseline vs stable models.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Load cached predictions
cache_dir = Path("mountaincar-cache")

# Find most recent predictions by modification time
import glob
import os

physics_file = cache_dir / "mc-physics-rollout.npy"
all_predictions = glob.glob(str(cache_dir / "prediction-*.npy"))
all_predictions.sort(key=os.path.getmtime, reverse=True)

# Find most recent baseline and stable/relaxed
baseline_file = None
stable_file = None

for f in all_predictions:
    fname = Path(f).name
    if 'baseline' in fname and baseline_file is None:
        baseline_file = f
    elif ('stable' in fname or 'relaxed' in fname) and stable_file is None:
        stable_file = f
    if baseline_file and stable_file:
        break

if not baseline_file or not stable_file or not physics_file.exists():
    print("❌ Missing prediction files. Run mountaincar_error.py first.")
    sys.exit(1)

# Load data
X_baseline = np.load(baseline_file)
X_stable = np.load(stable_file)
X_physics = np.load(physics_file)

stable_label = "Stable (relaxed)" if 'relaxed' in Path(stable_file).name else "Stable"

print(f"Loaded predictions:")
print(f"  Baseline: {baseline_file}")
print(f"  Stable: {stable_file}")
print(f"  Physics: {physics_file}")

# Select first trajectory
traj_idx = 0
steps = min(500, X_physics.shape[0])

pos_physics = X_physics[:steps, traj_idx, 0]
vel_physics = X_physics[:steps, traj_idx, 1]

pos_baseline = X_baseline[:steps, traj_idx, 0]
vel_baseline = X_baseline[:steps, traj_idx, 1]

pos_stable = X_stable[:steps, traj_idx, 0]
vel_stable = X_stable[:steps, traj_idx, 1]

# Create animation
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Position plot
line_physics, = ax1.plot([], [], 'k-', linewidth=3, label='Ground Truth', alpha=0.8)
line_baseline, = ax1.plot([], [], 'b--', linewidth=2.5, label='Baseline', alpha=0.9)
line_stable, = ax1.plot([], [], 'r:', linewidth=3, label=stable_label, alpha=0.9)
ax1.set_xlim(0, steps)
ax1.set_ylim(-1.3, 0.7)
ax1.set_xlabel('Time Step', fontsize=12)
ax1.set_ylabel('Position', fontsize=12)
ax1.set_title('Mountain Car Trajectory Comparison', fontsize=14, fontweight='bold')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)

# Velocity plot
line_physics_v, = ax2.plot([], [], 'k-', linewidth=3, label='Ground Truth', alpha=0.8)
line_baseline_v, = ax2.plot([], [], 'b--', linewidth=2.5, label='Baseline', alpha=0.9)
line_stable_v, = ax2.plot([], [], 'r:', linewidth=3, label=stable_label, alpha=0.9)
ax2.set_xlim(0, steps)
ax2.set_ylim(-0.08, 0.08)
ax2.set_xlabel('Time Step', fontsize=12)
ax2.set_ylabel('Velocity', fontsize=12)
ax2.legend(loc='upper right')
ax2.grid(True, alpha=0.3)

def init():
    line_physics.set_data([], [])
    line_baseline.set_data([], [])
    line_stable.set_data([], [])
    line_physics_v.set_data([], [])
    line_baseline_v.set_data([], [])
    line_stable_v.set_data([], [])
    return line_physics, line_baseline, line_stable, line_physics_v, line_baseline_v, line_stable_v

def animate(i):
    line_physics.set_data(range(i), pos_physics[:i])
    line_baseline.set_data(range(i), pos_baseline[:i])
    line_stable.set_data(range(i), pos_stable[:i])
    line_physics_v.set_data(range(i), vel_physics[:i])
    line_baseline_v.set_data(range(i), vel_baseline[:i])
    line_stable_v.set_data(range(i), vel_stable[:i])
    return line_physics, line_baseline, line_stable, line_physics_v, line_baseline_v, line_stable_v

print("\nGenerating animation...")
anim = animation.FuncAnimation(fig, animate, init_func=init, frames=steps, 
                              interval=20, blit=True, repeat=True)

output_path = Path("mountaincar_analysis/output/trajectory_animation.gif")
anim.save(output_path, writer='pillow', fps=30, dpi=100)

print(f"✅ Animation saved to {output_path}")
print(f"   {steps} frames at 30 fps")

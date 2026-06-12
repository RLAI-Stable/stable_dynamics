#!/usr/bin/env python3
# ABOUTME: Generate self-contained HTML report for Mountain Car comparison experiments
# ABOUTME: Embeds all plots as base64 and includes metrics summary table

import argparse
import base64
import glob
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


MODELS = [
    ('baseline', 'Standard NN'),
    ('learned_v', 'Learned V'),
    ('perfect_v', 'Perfect V'),
    ('perfect_v_scaled', 'Perfect V Scaled'),
]

COLORS = {
    'GT': 'black', 'Standard NN': '#3498db', 'Learned V': '#2ecc71',
    'Perfect V': '#e74c3c', 'Perfect V Scaled': '#e67e22',
}


def find_latest(results_dir, pattern):
    files = sorted(glob.glob(str(results_dir / pattern)))
    return files[-1] if files else None


def img_to_base64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


def steps_to_goal(traj, goal=0.45):
    for i in range(len(traj)):
        if traj[i, 0, 0] >= goal:
            return i
    return None


def compute_metrics(gt, pred):
    errors = np.sqrt(np.sum((gt - pred) ** 2, axis=(1, 2)))
    goal_step = steps_to_goal(pred)
    return {
        'cumulative_error': float(np.sum(errors)),
        'mean_error': float(np.mean(errors)),
        'final_pos_error': float(abs(gt[-1, 0, 0] - pred[-1, 0, 0])),
        'final_vel_error': float(abs(gt[-1, 0, 1] - pred[-1, 0, 1])),
        'goal_step': goal_step,
    }


def generate_comparison_plot(gt, trajectories, results_dir, exp_id):
    """Generate the 2x4 comparison grid and return the path."""
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))

    def make_trajs(loop):
        return [(gt, 'GT')] + [(trajectories[key][loop], label) for key, label in MODELS]

    def plot_row(row_axes, trajs, row_label):
        def style(label):
            return dict(color=COLORS[label], lw=2 if label == 'GT' else 1.5,
                        label=label, alpha=0.9 if label == 'GT' else 0.7)

        ax = row_axes[0]
        for traj, label in trajs:
            ax.plot(traj[:, 0, 0], traj[:, 0, 1], **style(label))
        ax.axvline(x=0.45, color='green', ls='--', alpha=0.5, label='Goal')
        ax.set_xlabel('Position'); ax.set_ylabel('Velocity')
        ax.set_title(f'Phase Space ({row_label})'); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        ax = row_axes[1]
        for traj, label in trajs:
            ax.plot(traj[:, 0, 0], **style(label))
        ax.axhline(y=0.45, color='green', ls='--', alpha=0.5)
        ax.set_xlabel('Step'); ax.set_ylabel('Position')
        ax.set_title(f'Position ({row_label})'); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        ax = row_axes[2]
        for traj, label in trajs:
            ax.plot(traj[:, 0, 1], **style(label))
        ax.set_xlabel('Step'); ax.set_ylabel('Velocity')
        ax.set_title(f'Velocity ({row_label})'); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        ax = row_axes[3]
        x_terrain = np.linspace(-1.2, 0.6, 200)
        ax.plot(x_terrain, np.sin(3 * x_terrain), 'k-', lw=2)
        ax.fill_between(x_terrain, np.sin(3 * x_terrain), -1.5, alpha=0.3, color='brown')
        for traj, label in trajs:
            pos = traj[-1, 0, 0]
            ax.scatter(pos, np.sin(3 * pos), c=COLORS[label], s=200, marker='s',
                       label=label, zorder=5, edgecolor='black')
        ax.axvline(x=0.45, color='green', ls='--', alpha=0.5)
        ax.set_xlabel('Position'); ax.set_ylabel('Height')
        ax.set_title(f'Final Positions ({row_label})'); ax.legend(fontsize=7); ax.set_xlim(-1.3, 0.7)

    plot_row(axes[0], make_trajs('open'), 'Open-Loop')
    plot_row(axes[1], make_trajs('closed'), 'Closed-Loop')

    plt.suptitle(f'Mountain Car Comparison: {exp_id}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = results_dir / f'comparison-{exp_id}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def fmt_goal(step, gt_step):
    if step is None:
        return '<span class="no">✗ No</span>'
    return f'<span class="yes">✓ Step {step}</span>'


def generate_html(exp_id, epochs, lr, gt_goal_step, all_metrics, plot_paths, command=''):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    comparison_b64 = img_to_base64(plot_paths['comparison'])
    individual_sections = ''
    for key, label in MODELS:
        img_path = plot_paths.get(key)
        if img_path and Path(img_path).exists():
            img_b64 = img_to_base64(img_path)
            m_open = all_metrics[key]['open']
            m_closed = all_metrics[key]['closed']
            individual_sections += f'''
        <div class="model-card">
            <h3>{label}</h3>
            <img src="data:image/png;base64,{img_b64}" />
            <table>
                <tr><th></th><th>Open-Loop</th><th>Closed-Loop</th></tr>
                <tr><td>Cumulative Error</td><td>{m_open["cumulative_error"]:.2f}</td><td>{m_closed["cumulative_error"]:.2f}</td></tr>
                <tr><td>Mean Error/Step</td><td>{m_open["mean_error"]:.4f}</td><td>{m_closed["mean_error"]:.4f}</td></tr>
                <tr><td>Final Pos Error</td><td>{m_open["final_pos_error"]:.4f}</td><td>{m_closed["final_pos_error"]:.4f}</td></tr>
                <tr><td>Final Vel Error</td><td>{m_open["final_vel_error"]:.4f}</td><td>{m_closed["final_vel_error"]:.4f}</td></tr>
                <tr><td>Goal Reached</td><td>{fmt_goal(m_open["goal_step"], gt_goal_step)}</td><td>{fmt_goal(m_closed["goal_step"], gt_goal_step)}</td></tr>
            </table>
        </div>'''

    # Build summary table rows
    summary_rows = ''
    for key, label in MODELS:
        m_o = all_metrics[key]['open']
        m_c = all_metrics[key]['closed']
        summary_rows += f'''
            <tr>
                <td><strong>{label}</strong></td>
                <td>{m_o["cumulative_error"]:.1f}</td><td>{m_c["cumulative_error"]:.1f}</td>
                <td>{m_o["mean_error"]:.3f}</td><td>{m_c["mean_error"]:.3f}</td>
                <td>{fmt_goal(m_o["goal_step"], gt_goal_step)}</td><td>{fmt_goal(m_c["goal_step"], gt_goal_step)}</td>
            </tr>'''

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Mountain Car Report: {exp_id}</title>
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
           background: #f5f5f5; color: #333; padding: 2rem; }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    header {{ background: #1a1a2e; color: white; padding: 1.5rem 2rem; border-radius: 8px; margin-bottom: 2rem; }}
    header h1 {{ font-size: 1.6rem; margin-bottom: 0.5rem; }}
    .meta {{ display: flex; gap: 2rem; font-size: 0.9rem; opacity: 0.8; }}
    .section {{ background: white; border-radius: 8px; padding: 1.5rem; margin-bottom: 1.5rem;
                box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .section h2 {{ font-size: 1.3rem; margin-bottom: 1rem; border-bottom: 2px solid #eee; padding-bottom: 0.5rem; }}
    .section img {{ width: 100%; border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; font-size: 0.9rem; }}
    th, td {{ padding: 0.5rem 0.75rem; text-align: center; border-bottom: 1px solid #eee; }}
    th {{ background: #f8f8f8; font-weight: 600; }}
    td:first-child {{ text-align: left; }}
    .yes {{ color: #27ae60; font-weight: 600; }}
    .no {{ color: #e74c3c; font-weight: 600; }}
    .models-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
    .model-card {{ background: white; border-radius: 8px; padding: 1.5rem;
                   box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .model-card h3 {{ margin-bottom: 0.75rem; }}
    .model-card img {{ width: 100%; border-radius: 4px; margin-bottom: 0.75rem; }}
    footer {{ text-align: center; font-size: 0.8rem; color: #999; margin-top: 2rem; }}
    .command {{ background: #1a1a2e; color: #a8e6cf; padding: 0.75rem 1rem; border-radius: 4px;
                font-family: monospace; font-size: 0.85rem; margin-top: 0.75rem; overflow-x: auto; white-space: pre; }}
    .notes {{ background: #fffde7; border-left: 4px solid #ffd54f; padding: 0.75rem 1rem;
              margin-top: 0.75rem; font-size: 0.9rem; border-radius: 0 4px 4px 0; }}
</style>
</head>
<body>
<div class="container">
    <header>
        <h1>Mountain Car Experiment Report</h1>
        <div class="meta">
            <span>Experiment: <strong>{exp_id}</strong></span>
            <span>Epochs: <strong>{epochs}</strong></span>
            <span>LR: <strong>{lr}</strong></span>
            <span>Generated: {timestamp}</span>
            <span>GT Goal: step {gt_goal_step if gt_goal_step else "N/A"}</span>
        </div>
        {'<div class="command">' + command + '</div>' if command else ''}
    </header>

    <div class="section">
        <h2>Summary</h2>
        <table>
            <tr>
                <th>Model</th>
                <th colspan="2">Cumulative Error</th>
                <th colspan="2">Mean Error/Step</th>
                <th colspan="2">Goal Reached</th>
            </tr>
            <tr><th></th><th>Open</th><th>Closed</th><th>Open</th><th>Closed</th><th>Open</th><th>Closed</th></tr>
            {summary_rows}
        </table>
    </div>

    <div class="section">
        <h2>Comparison</h2>
        <img src="data:image/png;base64,{comparison_b64}" />
    </div>

    <h2 style="margin-bottom:1rem;">Individual Models</h2>
    <div class="models-grid">
        {individual_sections}
    </div>

    <footer>stable_dynamics &mdash; Mountain Car experiment report</footer>
</div>
</body>
</html>'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('exp_id')
    parser.add_argument('--epochs', default='?')
    parser.add_argument('--lr', default='?')
    parser.add_argument('--command', default='', help='Command that was run')
    parser.add_argument('--notes', default='', help='Free-text notes for this run')
    args = parser.parse_args()

    results_dir = Path('mountaincar-cache/results')
    gt = np.load('mountaincar-cache/mc-physics-rollout.npy')
    gt_goal_step = steps_to_goal(gt)

    # Load all trajectories
    trajectories = {}
    for key, label in MODELS:
        trajectories[key] = {
            'open': np.load(find_latest(results_dir, f'prediction-open-*-{key}-{args.exp_id}.npy')),
            'closed': np.load(find_latest(results_dir, f'prediction-closed-*-{key}-{args.exp_id}.npy')),
        }

    # Generate comparison plot
    comparison_path = generate_comparison_plot(gt, trajectories, results_dir, args.exp_id)

    # Compute metrics
    all_metrics = {}
    for key, label in MODELS:
        all_metrics[key] = {
            'open': compute_metrics(gt, trajectories[key]['open']),
            'closed': compute_metrics(gt, trajectories[key]['closed']),
        }

    # Collect plot paths
    plot_paths = {'comparison': str(comparison_path)}
    for key, label in MODELS:
        p = results_dir / f'plot-{key}-{args.exp_id}.png'
        if p.exists():
            plot_paths[key] = str(p)

    html = generate_html(args.exp_id, args.epochs, args.lr, gt_goal_step,
                         all_metrics, plot_paths, command=args.command)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = results_dir / f'report-{args.exp_id}-{ts}.html'
    report_path.write_text(html)
    print(f'Saved report to {report_path}')


if __name__ == '__main__':
    main()

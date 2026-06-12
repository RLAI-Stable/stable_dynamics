#!/usr/bin/env python3
# ABOUTME: Rollout testing script for Mountain Car models
# ABOUTME: Evaluates model predictions against ground truth physics over long trajectories
# ABOUTME: Supports both open-loop (fixed actions) and closed-loop (policy-driven) evaluation

import argparse
import os
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from util import DynamicLoad, latest_file, setup_logging, to_variable
import json
import matplotlib.pyplot as plt

logger = setup_logging(os.path.basename(__file__))


def plot_evaluation(gt, pred_open, pred_closed, uuid, output_dir):
    """Generate trajectory visualization after evaluation"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    
    def mountain_height(x):
        return np.sin(3 * x)
    
    has_closed = pred_closed is not None
    
    # Phase space
    ax = axes[0, 0]
    ax.plot(gt[:, 0, 0], gt[:, 0, 1], 'k-', lw=2, label='Ground Truth')
    ax.plot(pred_open[:, 0, 0], pred_open[:, 0, 1], 'b-', lw=1.5, alpha=0.7, label='Open-loop')
    if has_closed:
        ax.plot(pred_closed[:, 0, 0], pred_closed[:, 0, 1], 'g-', lw=1.5, alpha=0.7, label='Closed-loop')
    ax.axvline(x=0.45, color='green', ls='--', alpha=0.5)
    ax.set_xlabel('Position'); ax.set_ylabel('Velocity')
    ax.set_title('Phase Space'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # Position over time
    ax = axes[0, 1]
    ax.plot(gt[:, 0, 0], 'k-', lw=2, label='Ground Truth')
    ax.plot(pred_open[:, 0, 0], 'b-', lw=1.5, alpha=0.7, label='Open-loop')
    if has_closed:
        ax.plot(pred_closed[:, 0, 0], 'g-', lw=1.5, alpha=0.7, label='Closed-loop')
    ax.axhline(y=0.45, color='green', ls='--', alpha=0.5)
    ax.set_xlabel('Step'); ax.set_ylabel('Position')
    ax.set_title('Position over Time'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # Terrain with final positions
    ax = axes[1, 0]
    x_terrain = np.linspace(-1.2, 0.6, 200)
    ax.plot(x_terrain, mountain_height(x_terrain), 'k-', lw=2)
    ax.fill_between(x_terrain, mountain_height(x_terrain), -1.5, alpha=0.3, color='brown')
    ax.scatter(gt[-1, 0, 0], mountain_height(gt[-1, 0, 0]), c='black', s=150, marker='s', label='GT', zorder=5)
    ax.scatter(pred_open[-1, 0, 0], mountain_height(pred_open[-1, 0, 0]), c='blue', s=150, marker='o', label='Open', zorder=5)
    if has_closed:
        ax.scatter(pred_closed[-1, 0, 0], mountain_height(pred_closed[-1, 0, 0]), c='green', s=150, marker='^', label='Closed', zorder=5)
    ax.axvline(x=0.45, color='green', ls='--', alpha=0.5)
    ax.set_xlabel('Position'); ax.set_ylabel('Height')
    ax.set_title('Final Positions'); ax.legend(); ax.set_xlim(-1.3, 0.7)
    
    # Velocity over time
    ax = axes[1, 1]
    ax.plot(gt[:, 0, 1], 'k-', lw=2, label='Ground Truth')
    ax.plot(pred_open[:, 0, 1], 'b-', lw=1.5, alpha=0.7, label='Open-loop')
    if has_closed:
        ax.plot(pred_closed[:, 0, 1], 'g-', lw=1.5, alpha=0.7, label='Closed-loop')
    ax.set_xlabel('Step'); ax.set_ylabel('Velocity')
    ax.set_title('Velocity over Time'); ax.legend(); ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Evaluation: {uuid}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plot_path = output_dir / f'plot-{uuid}.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {plot_path}")

def load_policy(policy_path):
    """Load RL policy from stable-baselines3"""
    try:
        from stable_baselines3 import SAC
        policy = SAC.load(policy_path)
        logger.info(f"Loaded RL policy from {policy_path}")
        return policy
    except Exception as e:
        logger.error(f"Failed to load policy: {e}")
        return None

def main(args):
    model = args.model.model
    model.load_state_dict(torch.load(args.weight))
    model.eval()
    if torch.cuda.is_available():
        model.cuda()

    physics = args.data._mountaincar_gen
    h = args.timestep

    logger.info("Loaded Mountain Car physics simulator")
    
    # Load policy if provided
    policy = None
    if args.policy:
        policy = load_policy(args.policy)
        if policy is None:
            logger.warning("Policy loading failed, falling back to random actions")

    now = datetime.now()
    dt_string = now.strftime("%d-%m-%Y|%H:%M:%S")

    cache_path = Path("mountaincar-cache") / "mc-physics-rollout.npy"
    uuid = args.uuid if hasattr(args, 'uuid') else "default"
    results_dir = Path("mountaincar-cache") / "results"
    results_dir.mkdir(exist_ok=True)
    
    predictions_path = results_dir / f"prediction-open-{dt_string}-{uuid}.npy"
    results_json_path = results_dir / f"results-{dt_string}-{uuid}.json"

    if not cache_path.exists() or (policy is not None and args.regenerate_cache):
        logger.info(f"Generating ground truth trajectories for {cache_path}")
        
        # Initialize random initial conditions (wider range to allow policy to reach goal)
        np.random.seed(42)  # Reproducible initial conditions
        X_init = np.zeros((args.number, 3)).astype(np.float32)
        X_init[:, 0] = np.random.uniform(-1.0, 0.4, args.number).astype(np.float32)  # pos: [-1.0, 0.4]
        X_init[:, 1] = np.random.uniform(-0.05, 0.05, args.number).astype(np.float32)  # vel: [-0.05, 0.05]
        
        # Ensure first trajectory starts in favorable position for reaching goal
        X_init[0, 0] = -0.5  # Middle of valley
        X_init[0, 1] = 0.0   # At rest
        
        X_phy = np.zeros((args.steps, *X_init.shape), dtype=np.float32)
        X_phy[0, ...] = X_init
        actions = np.zeros(args.steps, dtype=np.float32)
        
        for i in range(1, args.steps):
            if i % 50 == 0:
                logger.info(f"Timestep {i}/{args.steps}")
            
            # Get action from policy or random
            if policy is not None:
                # Use policy on ground truth state (batched for speed)
                state = X_phy[i-1, :, :2]  # [batch, 2] - position, velocity
                # Batch predict is faster
                actions_batch = []
                for j in range(args.number):
                    action, _ = policy.predict(state[j], deterministic=True)
                    actions_batch.append(action[0])
                action = np.array(actions_batch, dtype=np.float32)
                actions[i-1] = action[0]  # Store first trajectory's action
                X_phy[i-1, :, 2] = action
            else:
                # Random actions
                if i == 1:
                    actions = (np.random.rand(args.steps).astype(np.float32) - 0.5) * 2.0
                X_phy[i-1, :, 2] = actions[i-1]
            
            # RK4 integration
            k1 = h * physics(X_phy[i-1, ...])
            k2 = h * physics(X_phy[i-1, ...] + k1/2)
            k3 = h * physics(X_phy[i-1, ...] + k2/2)
            k4 = h * physics(X_phy[i-1, ...] + k3)
            X_phy[i, ...] = X_phy[i-1, ...] + 1/6 * (k1 + 2*k2 + 2*k3 + k4)
            
            # Clip to valid ranges
            X_phy[i, :, 0] = np.clip(X_phy[i, :, 0], -1.2, 0.6)  # position
            X_phy[i, :, 1] = np.clip(X_phy[i, :, 1], -0.07, 0.07)  # velocity
            
            assert not np.any(np.isnan(X_phy[i, ...]))

        np.save(cache_path, X_phy)
        np.save(cache_path.parent / "mc-physics-actions.npy", actions)
        logger.info(f"Saved ground truth trajectories to {cache_path}")
    else:
        X_phy = np.load(cache_path).astype(np.float32)
        actions = np.load(cache_path.parent / "mc-physics-actions.npy").astype(np.float32)
        logger.info(f"Loaded ground truth trajectories from {cache_path}")

    # Run both open-loop and closed-loop evaluations
    results = {}
    
    # OPEN-LOOP: Use cached actions from ground truth
    logger.info("Running OPEN-LOOP evaluation (fixed actions)...")
    X_nn = to_variable(torch.tensor(X_phy[0, :, :]), cuda=torch.cuda.is_available())
    errors_open = np.zeros((args.steps,))
    X_pred_open = np.zeros((args.steps, *X_nn.shape))
    X_pred_open[0, ...] = X_nn.cpu().detach().numpy()

    for i in range(1, args.steps):
        if i % 50 == 0:
            logger.info(f"Open-loop timestep {i}/{args.steps}")
        
        # Use cached action
        X_nn_np = X_nn.cpu().detach().numpy()
        X_nn_np[:, 2] = actions[i-1]
        X_nn = to_variable(torch.tensor(X_nn_np, dtype=torch.float32), cuda=torch.cuda.is_available())
        X_nn.requires_grad = True
        
        # RK4 integration with model
        k1 = h * model(X_nn)
        k1 = k1.detach()
        k2 = h * model(X_nn + k1/2)
        k2 = k2.detach()
        k3 = h * model(X_nn + k2/2)
        k3 = k3.detach()
        k4 = h * model(X_nn + k3)
        k4 = k4.detach()
        X_nn = X_nn + 1/6*(k1 + 2*k2 + 2*k3 + k4)
        X_nn = X_nn.detach()
        
        # Clip to valid ranges
        X_nn[:, 0] = torch.clamp(X_nn[:, 0], -1.2, 0.6)
        X_nn[:, 1] = torch.clamp(X_nn[:, 1], -0.07, 0.07)
        
        y = X_nn.cpu().numpy()
        X_pred_open[i, ...] = y
        
        # Compute errors (position and velocity only)
        pos_error = np.sum((X_phy[i, :, 0] - y[:, 0])**2)
        vel_error = np.sum((X_phy[i, :, 1] - y[:, 1])**2)
        errors_open[i] = pos_error + vel_error

    results['open_loop'] = {
        'cumulative_error': float(np.sum(errors_open)),
        'mean_error': float(np.mean(errors_open)),
        'final_pos_error': float(np.mean(np.abs(X_phy[-1, :, 0] - X_pred_open[-1, :, 0]))),
        'final_vel_error': float(np.mean(np.abs(X_phy[-1, :, 1] - X_pred_open[-1, :, 1])))
    }
    
    # CLOSED-LOOP: Policy queries model states (only if policy provided)
    if policy is not None:
        logger.info("Running CLOSED-LOOP evaluation (policy-driven)...")
        X_nn = to_variable(torch.tensor(X_phy[0, :, :]), cuda=torch.cuda.is_available())
        errors_closed = np.zeros((args.steps,))
        X_pred_closed = np.zeros((args.steps, *X_nn.shape))
        X_pred_closed[0, ...] = X_nn.cpu().detach().numpy()

        for i in range(1, args.steps):
            if i % 50 == 0:
                logger.info(f"Closed-loop timestep {i}/{args.steps}")
            
            # Query policy with MODEL's predicted state
            X_nn_np = X_nn.cpu().detach().numpy()
            state = X_nn_np[:, :2]  # position, velocity
            action = np.array([policy.predict(state[j], deterministic=True)[0][0] 
                              for j in range(args.number)], dtype=np.float32)
            X_nn_np[:, 2] = action
            
            X_nn = to_variable(torch.tensor(X_nn_np, dtype=torch.float32), cuda=torch.cuda.is_available())
            X_nn.requires_grad = True
            
            # RK4 integration with model
            k1 = h * model(X_nn)
            k1 = k1.detach()
            k2 = h * model(X_nn + k1/2)
            k2 = k2.detach()
            k3 = h * model(X_nn + k2/2)
            k3 = k3.detach()
            k4 = h * model(X_nn + k3)
            k4 = k4.detach()
            X_nn = X_nn + 1/6*(k1 + 2*k2 + 2*k3 + k4)
            X_nn = X_nn.detach()
            
            # Clip to valid ranges
            X_nn[:, 0] = torch.clamp(X_nn[:, 0], -1.2, 0.6)
            X_nn[:, 1] = torch.clamp(X_nn[:, 1], -0.07, 0.07)
            
            y = X_nn.cpu().numpy()
            X_pred_closed[i, ...] = y
            
            # Compute errors
            pos_error = np.sum((X_phy[i, :, 0] - y[:, 0])**2)
            vel_error = np.sum((X_phy[i, :, 1] - y[:, 1])**2)
            errors_closed[i] = pos_error + vel_error

        results['closed_loop'] = {
            'cumulative_error': float(np.sum(errors_closed)),
            'mean_error': float(np.mean(errors_closed)),
            'final_pos_error': float(np.mean(np.abs(X_phy[-1, :, 0] - X_pred_closed[-1, :, 0]))),
            'final_vel_error': float(np.mean(np.abs(X_phy[-1, :, 1] - X_pred_closed[-1, :, 1])))
        }
        
        # Save closed-loop predictions
        np.save(predictions_path.parent / f"prediction-closed-{dt_string}-{uuid}.npy", X_pred_closed)

    # Print results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    
    # Check if goal was reached (pos >= 0.45)
    goal = 0.45
    def steps_to_goal(traj):
        for i in range(len(traj)):
            if traj[i, 0, 0] >= goal:
                return i
        return None
    
    gt_steps = steps_to_goal(X_phy)
    open_steps = steps_to_goal(X_pred_open)
    
    print(f"\nOPEN-LOOP (fixed actions from ground truth):")
    print(f"  Cumulative error: {results['open_loop']['cumulative_error']:.6f}")
    print(f"  Mean error/step:  {results['open_loop']['mean_error']:.6f}")
    print(f"  Final pos error:  {results['open_loop']['final_pos_error']:.6f}")
    print(f"  Final vel error:  {results['open_loop']['final_vel_error']:.6f}")
    print(f"  Goal reached:     {'YES at step ' + str(open_steps) if open_steps else 'NO'} (GT: step {gt_steps})")
    
    results['open_loop']['goal_reached'] = open_steps is not None
    results['open_loop']['steps_to_goal'] = open_steps
    
    if 'closed_loop' in results:
        closed_steps = steps_to_goal(X_pred_closed)
        print(f"\nCLOSED-LOOP (policy queries model states):")
        print(f"  Cumulative error: {results['closed_loop']['cumulative_error']:.6f}")
        print(f"  Mean error/step:  {results['closed_loop']['mean_error']:.6f}")
        print(f"  Final pos error:  {results['closed_loop']['final_pos_error']:.6f}")
        print(f"  Final vel error:  {results['closed_loop']['final_vel_error']:.6f}")
        print(f"  Goal reached:     {'YES at step ' + str(closed_steps) if closed_steps else 'NO'} (GT: step {gt_steps})")
        results['closed_loop']['goal_reached'] = closed_steps is not None
        results['closed_loop']['steps_to_goal'] = closed_steps
    
    print("="*70)

    # Save results
    np.save(predictions_path, X_pred_open)
    with open(results_json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Saved open-loop predictions to {predictions_path}")
    logger.info(f"Saved results to {results_json_path}")
    
    # Generate visualization
    X_pred_closed_plot = X_pred_closed if 'closed_loop' in results else None
    plot_evaluation(X_phy, X_pred_open, X_pred_closed_plot, uuid, results_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test Mountain Car model rollout accuracy')
    parser.add_argument('data', type=DynamicLoad("datasets"), help='dataset (use mountaincar)')
    parser.add_argument('model', type=DynamicLoad("models"), help='model to test')
    parser.add_argument('weight', type=str, help='path to model weights')
    parser.add_argument('steps', type=int, help='number of rollout steps')
    parser.add_argument('--timestep', type=float, default=1.0, help='integration timestep (1.0 matches Gymnasium)')
    parser.add_argument('--number', type=int, default=10, help='number of trajectories')
    parser.add_argument('--uuid', type=str, default='default', help='unique identifier for this run')
    parser.add_argument('--policy', type=str, default=None, help='path to RL policy (stable-baselines3)')
    parser.add_argument('--regenerate-cache', action='store_true', help='regenerate ground truth cache')
    
    args = parser.parse_args()
    main(args)

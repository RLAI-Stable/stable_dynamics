#!/usr/bin/env python3
# ABOUTME: Rollout testing script for Mountain Car models
# ABOUTME: Evaluates model predictions against ground truth physics over long trajectories

import argparse
import os
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from util import DynamicLoad, latest_file, setup_logging, to_variable

logger = setup_logging(os.path.basename(__file__))

def main(args):
    model = args.model.model
    model.load_state_dict(torch.load(args.weight))
    model.eval()
    if torch.cuda.is_available():
        model.cuda()

    physics = args.data._mountaincar_gen
    h = args.timestep

    logger.info("Loaded Mountain Car physics simulator")

    now = datetime.now()
    dt_string = now.strftime("%d-%m-%Y|%H:%M:%S")

    cache_path = Path("mountaincar-cache") / "mc-physics-rollout.npy"
    uuid = args.uuid if hasattr(args, 'uuid') else "default"
    predictions_path = Path("mountaincar-cache") / f"prediction-{dt_string}-{uuid}.npy"

    if not cache_path.exists():
        logger.info(f"Generating ground truth trajectories for {cache_path}")
        
        # Initialize random initial conditions
        X_init = np.zeros((args.number, 3)).astype(np.float32)
        X_init[:, 0] = (np.random.rand(args.number).astype(np.float32) - 0.5) * 1.0 - 0.3  # pos: [-0.8, 0.2]
        X_init[:, 1] = (np.random.rand(args.number).astype(np.float32) - 0.5) * 0.1  # vel: [-0.05, 0.05]
        
        # np.random.seed(42) TODO: uncomment here when you want to always test the model against the same sequence
        actions = (np.random.rand(args.steps).astype(np.float32) - 0.5) * 2.0  # force: [-1, 1]

        X_phy = np.zeros((args.steps, *X_init.shape), dtype=np.float32)
        X_phy[0, ...] = X_init
        
        for i in range(1, args.steps):
            if i % 50 == 0:
                logger.info(f"Timestep {i}/{args.steps}")
            
            # Set action for this timestep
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

    # Model rollout
    X_nn = to_variable(torch.tensor(X_phy[0, :, :]), cuda=torch.cuda.is_available())
    errors = np.zeros((args.steps,))
    X_pred = np.zeros((args.steps, *X_nn.shape))
    X_pred[0, ...] = X_nn.cpu().detach().numpy()

    for i in range(1, args.steps):
        if i % 50 == 0:
            logger.info(f"Model prediction timestep {i}/{args.steps}")
        
        # Set action (create new tensor with action)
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
        X_pred[i, ...] = y
        
        # Compute errors (position and velocity only, ignore force)
        pos_error = np.sum((X_phy[i, :, 0] - y[:, 0])**2)
        vel_error = np.sum((X_phy[i, :, 1] - y[:, 1])**2)
        errors[i] = pos_error + vel_error

    # Print summary
    for i in range(0, args.steps, max(1, args.steps // 10)):
        cum_error = np.sum(errors[0:i]) if i > 0 else 0
        print(f"Step {i:4d}  |  Cum. error: {cum_error:12.6f}  |  Error: {errors[i]:12.6f}")

    np.save(predictions_path, X_pred)
    logger.info(f"Saved predictions to {predictions_path}")
    
    print(f"\nFinal cumulative error: {np.sum(errors):.6f}")
    print(f"Mean error per step: {np.mean(errors):.6f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test Mountain Car model rollout accuracy')
    parser.add_argument('data', type=DynamicLoad("datasets"), help='dataset (use mountaincar)')
    parser.add_argument('model', type=DynamicLoad("models"), help='model to test')
    parser.add_argument('weight', type=str, help='path to model weights')
    parser.add_argument('steps', type=int, help='number of rollout steps')
    parser.add_argument('--timestep', type=float, default=0.01, help='integration timestep')
    parser.add_argument('--number', type=int, default=10, help='number of trajectories')
    parser.add_argument('--uuid', type=str, default='default', help='unique identifier for this run')
    
    args = parser.parse_args()
    main(args)

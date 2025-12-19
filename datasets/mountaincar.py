# ABOUTME: Mountain Car Continuous dataset for stable dynamics training
# ABOUTME: Generates state-action pairs and their derivatives for learning control policies

import numpy as np
import torch
from pathlib import Path

CACHE = Path("mountaincar-cache")


def mountaincar_gradient():
    """
    Returns a function that computes Mountain Car Continuous dynamics.
    
    Dynamics (matching Gymnasium MountainCarContinuous-v0):
        dposition/dt = velocity
        dvelocity/dt = force * 0.0015 - 0.0025 * cos(3 * position)
    
    Returns:
        gradient function that takes state-action pairs [pos, vel, force] 
        and returns derivatives [dpos/dt, dvel/dt, 0]
    """
    def gradient(state_action):
        """
        Compute state derivatives for Mountain Car dynamics.
        
        Args:
            state_action: numpy array of shape [batch, 3] containing [position, velocity, force]
        
        Returns:
            numpy array of shape [batch, 3] containing [dposition/dt, dvelocity/dt, 0]
        """
        pos = state_action[:, 0:1]
        vel = state_action[:, 1:2]
        force = state_action[:, 2:3]
        
        # Mountain car dynamics (no friction, matching Gymnasium)
        dpos = vel
        dvel = force * 0.0015 - 0.0025 * np.cos(3 * pos)
        dforce = np.zeros_like(force)  # Force doesn't change (it's the action)
        
        return np.concatenate([dpos, dvel, dforce], axis=1)
    
    return gradient


def build(props):
    """
    Build Mountain Car dataset following the same pattern as pendulum dataset.
    
    Args:
        props: Dictionary of properties. Supports:
            - 'test': if present, creates test dataset instead of train dataset
    
    Returns:
        torch.utils.data.TensorDataset with:
            - X: state-action pairs [position, velocity, force]
            - Y: derivatives [dposition/dt, dvelocity/dt, 0]
    """
    test = "test" if "test" in props else "train"
    cache_path = CACHE / f"mc-{test}.npz"
    CACHE.mkdir(exist_ok=True)
    
    if not cache_path.exists():
        # Generate random state-action pairs
        NUM_EXAMPLES = 10000
        
        # Sample uniformly from valid ranges
        # Position: [-1.2, 0.6], Velocity: [-0.07, 0.07], Force: [-1, 1]
        X = np.random.rand(NUM_EXAMPLES, 3).astype(np.float32)
        X[:, 0] = X[:, 0] * 1.8 - 1.2  # position range
        X[:, 1] = X[:, 1] * 0.14 - 0.07  # velocity range
        X[:, 2] = X[:, 2] * 2 - 1  # force range
        
        # Compute derivatives using dynamics
        mc_gen = mountaincar_gradient()
        Y = mc_gen(X)
        
        # Cache to disk
        np.savez(cache_path, X=X, Y=Y)
    else:
        # Load from cache
        load = np.load(cache_path)
        X = load["X"]
        Y = load["Y"]
    
    # Create PyTorch dataset
    rv = torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(Y))
    
    # Attach helper attributes for compatibility with evaluation scripts
    rv._mountaincar_gen = mountaincar_gradient()
    
    return rv

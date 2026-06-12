# ABOUTME: True energy function for Mountain Car Continuous environment
# ABOUTME: Provides correct mechanical energy calculation based on dynamics

import numpy as np
import torch


def mountaincar_energy_numpy(pos, vel):
    """
    True mechanical energy for Mountain Car Continuous.
    
    Based on the dynamics (matching Gymnasium MountainCarContinuous-v0):
        dvelocity/dt = force * 0.0015 - 0.0025 * cos(3 * position)
    
    The conservative force term is: -0.0025 * cos(3 * pos)
    Therefore, the potential energy is the integral: 0.0025 * sin(3 * pos) / 3
    
    Args:
        pos: Position(s) in range [-1.2, 0.6]
        vel: Velocity(ies) in range [-0.07, 0.07]
    
    Returns:
        Total mechanical energy E = KE + PE
    """
    # Kinetic energy (mass = 1 implicit in dynamics)
    KE = 0.5 * vel**2
    
    # Potential energy from terrain
    # Gravity coefficient: 0.0025
    # Height function: sin(3*pos) / 3 (integral of cos(3*pos))
    PE = 0.0025 * np.sin(3 * pos) / 3
    
    return KE + PE


def mountaincar_energy_torch(state):
    """
    PyTorch version of Mountain Car energy function.
    
    Args:
        state: Tensor of shape [batch, 2] or [batch, 3] containing [pos, vel] or [pos, vel, force]
    
    Returns:
        Tensor of shape [batch, 1] containing energy values
    """
    pos = state[:, 0:1]
    vel = state[:, 1:2]
    
    # Kinetic energy
    KE = 0.5 * vel**2
    
    # Potential energy
    PE = 0.0025 * torch.sin(3 * pos) / 3
    
    return KE + PE


# Scale factor to match learned ICNN gradient magnitudes (~280x larger than raw energy gradients)
MOUNTAINCAR_ENERGY_SCALE = 280.0


def mountaincar_energy_scaled_torch(state):
    """Scaled version of Mountain Car energy so that ||∇V|| ≈ ||∇V_ICNN||."""
    return MOUNTAINCAR_ENERGY_SCALE * mountaincar_energy_torch(state)


def mountaincar_energy_gradient_numpy(pos, vel):
    """
    Gradient of true energy: [∂E/∂pos, ∂E/∂vel]
    
    Args:
        pos: Position(s)
        vel: Velocity(ies)
    
    Returns:
        Tuple of (dE_dpos, dE_dvel)
    """
    # ∂E/∂pos = ∂PE/∂pos = 0.0025 * cos(3*pos) * 3 / 3 = 0.0025 * cos(3*pos)
    dE_dpos = 0.0025 * np.cos(3 * pos)
    
    # ∂E/∂vel = ∂KE/∂vel = vel
    dE_dvel = vel
    
    return dE_dpos, dE_dvel


def mountaincar_energy(n=None, **kwargs):
    """
    Factory function compatible with pendulum_energy interface.
    Returns a PyTorch energy function for Mountain Car.
    
    Args:
        n: Ignored (for compatibility with pendulum interface)
        **kwargs: Additional arguments (ignored)
    
    Returns:
        Function that takes state tensor and returns energy
    """
    return mountaincar_energy_torch


# Convenience exports
__all__ = [
    'mountaincar_energy_numpy',
    'mountaincar_energy_torch', 
    'mountaincar_energy_gradient_numpy',
    'mountaincar_energy'
]

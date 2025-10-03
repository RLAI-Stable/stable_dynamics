#!/usr/bin/env python3

import torch
import torch.nn as nn
from models import stabledynamics

def test_mode_switching():
    """Test that mode switching works correctly"""
    print("=== Testing Mode Switching ===")
    
    # Create a simple model setup
    fhat = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 2))
    V = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 1))
    
    # Test default mode (standard_v)
    model = stabledynamics.Dynamics(fhat, V, alpha=0.1)
    print(f"Initial mode: {model.mode}")
    print(f"V parameters require_grad: {[p.requires_grad for p in model.V.parameters()]}")
    
    # Test switching to frozen_v
    model.update_training_mode("frozen_v")
    print(f"After switching to frozen_v: {model.mode}")
    print(f"V parameters require_grad: {[p.requires_grad for p in model.V.parameters()]}")
    
    # Test switching back to standard_v
    model.update_training_mode("standard_v")
    print(f"After switching to standard_v: {model.mode}")
    print(f"V parameters require_grad: {[p.requires_grad for p in model.V.parameters()]}")
    
    # Test creating model in frozen_v mode
    model_frozen = stabledynamics.Dynamics(fhat, V, alpha=0.1, mode="frozen_v")
    print(f"Model created in frozen_v mode: {model_frozen.mode}")
    print(f"V parameters require_grad: {[p.requires_grad for p in model_frozen.V.parameters()]}")

def test_forward_behavior():
    """Test that forward behavior differs between modes"""
    print("\n=== Testing Forward Behavior ===")
    
    # Create model
    fhat = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 2))
    V = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 1))
    model = stabledynamics.Dynamics(fhat, V, alpha=0.1)
    
    # Create test input (keep requires_grad=True for gradient computation)
    x = torch.randn(5, 2, requires_grad=True)
    
    # Test frozen_v mode (should return unconstrained fx)
    model.update_training_mode("frozen_v")
    fx_unconstrained = model.fhat(x)
    output_frozen = model(x)
    print(f"Frozen V mode - output equals fx: {torch.allclose(output_frozen, fx_unconstrained)}")
    
    # Test standard_v mode (should apply constraints)
    model.update_training_mode("standard_v")
    
    # Create fresh input since the previous computation may have consumed the graph
    x_fresh = torch.randn(5, 2, requires_grad=True)  
    fx_fresh = model.fhat(x_fresh)
    output_constrained = model(x_fresh)
    print(f"Standard V mode - output differs from fx: {not torch.allclose(output_constrained, fx_fresh)}")

def test_configuration():
    """Test that configuration works with new mode parameter"""
    print("\n=== Testing Configuration ===")
    
    # Test default configuration (should be standard_v)
    props = {
        "latent_space_dim": "2",
        "projfn": "NN",
        "a": "0.1"
    }
    stabledynamics.configure(props)
    model = stabledynamics.model
    print(f"Default config mode: {model.mode}")
    
    # Test frozen_v configuration
    props["mode"] = "frozen_v"
    stabledynamics.configure(props)
    model = stabledynamics.model
    print(f"Frozen V config mode: {model.mode}")
    print(f"V parameters require_grad: {[p.requires_grad for p in model.V.parameters()]}")

if __name__ == "__main__":
    test_mode_switching()
    test_forward_behavior()
    test_configuration()
    print("\n=== All tests completed! ===")

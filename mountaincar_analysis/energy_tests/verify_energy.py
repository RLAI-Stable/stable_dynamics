#!/usr/bin/env python3
"""Verify that the corrected energy function is consistent with dynamics."""

import numpy as np
from models.mountaincar_energy import mountaincar_energy_numpy, mountaincar_energy_gradient_numpy

# Test at a few points
positions = np.array([-1.0, -0.5, 0.0, 0.3, 0.5])
velocities = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

print("=" * 70)
print("VERIFYING MOUNTAIN CAR ENERGY FUNCTION")
print("=" * 70)

print("\n1. Energy values at different positions (vel=0):")
for pos in positions:
    E = mountaincar_energy_numpy(pos, 0.0)
    print(f"   pos={pos:5.2f}: E={E:.6f}")

print("\n2. Checking ∂PE/∂pos matches gravity term in dynamics:")
print("   Dynamics: dvel/dt = force*0.0015 - 0.0025*cos(3*pos) - vel*0.1")
print("   Gravity term: -0.0025*cos(3*pos)")
print("   ∂PE/∂pos should equal: 0.0025*cos(3*pos)")

for pos in positions:
    # Compute gradient from energy function
    dE_dpos, _ = mountaincar_energy_gradient_numpy(pos, 0.0)
    
    # Expected from dynamics (gravity term without negative sign)
    expected = 0.0025 * np.cos(3 * pos)
    
    match = "✅" if np.abs(dE_dpos - expected) < 1e-10 else "❌"
    print(f"   pos={pos:5.2f}: ∂PE/∂pos={dE_dpos:.6f}, expected={expected:.6f} {match}")

print("\n3. Numerical derivative check:")
epsilon = 1e-6
for pos in positions:
    # Numerical derivative
    E_plus = mountaincar_energy_numpy(pos + epsilon, 0.0)
    E_minus = mountaincar_energy_numpy(pos - epsilon, 0.0)
    numerical_grad = (E_plus - E_minus) / (2 * epsilon)
    
    # Analytical derivative
    analytical_grad, _ = mountaincar_energy_gradient_numpy(pos, 0.0)
    
    match = "✅" if np.abs(numerical_grad - analytical_grad) < 1e-6 else "❌"
    print(f"   pos={pos:5.2f}: numerical={numerical_grad:.6f}, analytical={analytical_grad:.6f} {match}")

print("\n4. Energy scale comparison:")
print(f"   Old (WRONG): PE = 9.81 * sin(3*pos)")
print(f"   New (CORRECT): PE = 0.0025 * sin(3*pos) / 3")
pos_test = 0.5
old_PE = 9.81 * np.sin(3 * pos_test)
new_PE = 0.0025 * np.sin(3 * pos_test) / 3
print(f"   At pos={pos_test}: old PE={old_PE:.6f}, new PE={new_PE:.6f}")
print(f"   Ratio: {old_PE/new_PE:.1f}x too large!")

print("\n5. Energy at valley bottom (pos=-0.5) with different velocities:")
print("   Valley bottom is around pos=-0.5 (where cos(3*pos) ≈ 0)")
valley_pos = -0.5
velocities_test = np.linspace(-0.07, 0.07, 11)
print(f"\n   Position fixed at: {valley_pos}")
print(f"   {'Velocity':>10} | {'KE':>10} | {'PE':>10} | {'Total E':>10}")
print("   " + "-" * 50)
for vel in velocities_test:
    E = mountaincar_energy_numpy(valley_pos, vel)
    KE = 0.5 * vel**2
    PE = E - KE
    print(f"   {vel:10.4f} | {KE:10.6f} | {PE:10.6f} | {E:10.6f}")

print("\n   Observations:")
print("   - KE increases quadratically with velocity (0.5*v²)")
print("   - PE stays constant (depends only on position)")
print("   - Total energy = KE + PE")

print("\n" + "=" * 70)
print("✅ VERIFICATION COMPLETE")
print("=" * 70)

import torch
from models.pendulum_energy import pendulum_energy, NoisyPendulumEnergy

# Test with a simple pendulum (n=1)
n = 1

# Create both energy functions
clean_energy = pendulum_energy(n)
noisy_energy = NoisyPendulumEnergy(n, noise_std=0.2, clip_min=-0.6, clip_max=0.6)

# Test state: pendulum at 45 degrees with zero velocity
test_state = torch.tensor([[torch.pi/4, 0.0]])

# Calculate energies multiple times to see the noise effect
print("Clean energy (same every time):")
for i in range(5):
    clean_val = clean_energy(test_state)
    print(f"  Run {i+1}: {clean_val.item():.6f}")

print("\nNoisy energy (different each time due to Gaussian noise):")
noisy_values = []
for i in range(10):
    noisy_val = noisy_energy(test_state)
    noisy_values.append(noisy_val.item())
    print(f"  Run {i+1}: {noisy_val.item():.6f}")

# Calculate statistics
noisy_values_tensor = torch.tensor(noisy_values)
mean_noisy = noisy_values_tensor.mean().item()
std_noisy = noisy_values_tensor.std().item()
min_noisy = noisy_values_tensor.min().item()
max_noisy = noisy_values_tensor.max().item()

print(f"\nNoisy energy statistics over 10 runs:")
print(f"  Mean: {mean_noisy:.6f}")
print(f"  Std:  {std_noisy:.6f}")
print(f"  Min:  {min_noisy:.6f}")
print(f"  Max:  {max_noisy:.6f}")
print(f"  Range: {max_noisy - min_noisy:.6f}")

# Test with different states
print("\nTesting with different pendulum states:")
states = [
    (torch.tensor([[0.0, 0.0]]), "Rest position"),
    (torch.tensor([[torch.pi/2, 0.0]]), "90 degrees"),
    (torch.tensor([[torch.pi, 0.0]]), "Inverted position"),
    (torch.tensor([[0.0, 1.0]]), "Rest with velocity")
]

for state, description in states:
    clean_val = clean_energy(state).item()
    noisy_vals = [noisy_energy(state).item() for _ in range(5)]
    noise_mean = sum(noisy_vals) / len(noisy_vals)
    print(f"\n{description}:")
    print(f"  Clean energy: {clean_val:.6f}")
    print(f"  Noisy energy (5 samples): {noisy_vals}")
    print(f"  Noise mean: {noise_mean:.6f}")
    print(f"  Difference: {noise_mean - clean_val:.6f}")

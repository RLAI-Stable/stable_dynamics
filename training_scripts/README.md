# Training Scripts

This directory contains all the training orchestration scripts for the stable dynamics project.

## Scripts Overview

### Main Orchestration Scripts
- `train_many` - Main training script with hyperparameter sweeps (PSD-REHU method)
- `train_many_known` - Training with known energy function (ActualPendulumEnergy)

### Core Training Scripts
- `train_pendulum_stable` - Core stable pendulum training 
- `train_pendulum_stable_knownV` - Pendulum training with known V function
- `train_pendulum_simple` - Simple pendulum training without stability constraints

### VAE Training Scripts
- `train_vae_simple` - Simple VAE training
- `train_vae_stable` - Stable VAE training with Lyapunov constraints

### Other
- `train_lstm.py` - LSTM training script

## Usage

Run scripts from the project root directory:
```bash
# For pendulum training
./training_scripts/train_many 1  # Train 2-segment pendulum

# For VAE training  
./training_scripts/train_vae_simple dataset_name
```

## Path Structure

All scripts have been updated to reference the root directory correctly:
- `../train.py` - Main training Python script
- `../.colorize` - Output colorization utility
- `../pendulum_error.py` - Error evaluation script
- `../render_vae` - VAE rendering script

## Organization Benefits

- Cleaner root directory
- Logical grouping of training-related scripts
- Easier to find and manage training workflows
- Maintains all existing functionality

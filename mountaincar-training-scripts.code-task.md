# Task: Create Mountain Car Training Scripts for Baseline vs Stable Comparison

## Description
Create training scripts to compare a standard neural network (baseline) against the stable dynamics model on the Mountain Car dataset. Include both training scripts and evaluation/rollout testing capabilities.

## Background
The codebase has existing training scripts for pendulum (e.g., `train_pendulum_stable`) and evaluation scripts (e.g., `pendulum_error.py`) that perform rollout testing. We need similar scripts for Mountain Car to compare model stability over long-term predictions.

## Technical Requirements
1. Create `training_scripts/train_mountaincar_baseline` for standard NN training
2. Create `training_scripts/train_mountaincar_stable` for stable dynamics training
3. Both scripts should support configurable epochs (default to low values for testing: 50 epochs)
4. Scripts should follow the same pattern as existing pendulum training scripts
5. Use appropriate model configurations:
   - Baseline: `simple[latent_space_dim=3,hp=64,h=64]`
   - Stable: `stabledynamics[latent_space_dim=3,a=0.0,projfn=PSICNN,projfn_eps=0.01,hp=64,h=64,mode=standard_v]`

## Dependencies
- Existing `train.py` training loop
- Existing `mountaincar` dataset
- Existing model definitions in `models/simple.py` and `models/stabledynamics.py`
- Bash scripting for training scripts

## Implementation Approach
1. Create bash training scripts following the pattern from `train_pendulum_stable`
2. Use latent_space_dim=3 (position, velocity, force)
3. Set reasonable defaults: batch_size=128, lr=0.001, epochs=50 (for testing)
4. Save outputs to `experiments/mountaincar-{EXP_ID}/{baseline|stable}/`
5. Make scripts executable with `chmod +x`

## Acceptance Criteria

1. **Baseline Training Script**
   - Given `train_mountaincar_baseline` is executed with experiment ID
   - When the script runs
   - Then it trains a simple NN model on mountaincar dataset

2. **Stable Training Script**
   - Given `train_mountaincar_stable` is executed with experiment ID
   - When the script runs
   - Then it trains a stable dynamics model on mountaincar dataset

3. **Configurable Parameters**
   - Given scripts accept command-line arguments
   - When called with different parameters
   - Then learning rate and epochs can be customized

4. **Output Organization**
   - Given training completes
   - When checkpoints are saved
   - Then they are organized in separate baseline/stable directories

5. **Script Executability**
   - Given scripts are created
   - When checked with `ls -la`
   - Then they have executable permissions

6. **Low Epoch Default**
   - Given scripts are called without epoch parameter
   - When training starts
   - Then it defaults to 50 epochs for quick testing

## Metadata
- **Complexity**: Low
- **Labels**: Training, Scripts, Mountain Car, Comparison
- **Required Skills**: Bash scripting, Understanding of training pipeline

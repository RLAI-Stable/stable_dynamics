# Two-Phase Training Implementation

This implementation adds support for **two-phase training** to the stable dynamics neural network, addressing the need to have a first phase of learning where V (the Lyapunov function) is a no-op, followed by a second phase where V is activated and constraints are enforced.

## What Was Implemented

### 1. Enhanced `Dynamics` Class (`models/stabledynamics.py`)

- **New Parameters**:
  - `training_phase`: Controls which phase the model is in (1 or 2)
  - `training_phase` can be set in the model configuration

- **New Methods**:
  - `set_training_phase(phase)`: Switch between training phases
  - `_update_v_grad_state()`: Automatically freeze/unfreeze V parameters based on phase

- **Two-Phase Forward Pass**:
  - **Phase 1**: Returns unconstrained dynamics (`fx` only), V parameters are frozen
  - **Phase 2**: Applies full stability constraints with V function, V parameters are unfrozen

### 2. Enhanced Training Script (`train.py`)

- **New Command Line Arguments**:
  - `--is-two-phase`: Enable two-phase training mode
  - `--phase1-ratio`: Ratio of epochs for phase 1 (default: 0.5)

- **Training Logic**:
  - Automatically calculates phase boundaries based on total epochs and ratio
  - Recreates optimizer when switching to phase 2 to include unfrozen V parameters
  - Separate logging for each phase (TRAIN_P1/TEST_P1 and TRAIN_P2/TEST_P2)

### 3. New Training Script (`training_scripts/train_pendulum_stable_twophase`)

- Shell script that wraps the enhanced training functionality
- Accepts `PHASE1_RATIO` as the 10th parameter (defaults to 0.5)
- Uses the same experiment structure as existing scripts

### 4. Test Suite (`test_two_phase.py`)

- Verifies that V parameters are correctly frozen/unfrozen
- Confirms that phase 1 and phase 2 produce different outputs
- Tests command line argument parsing

## How It Works

### Phase 1 (Unconstrained Learning)
```python
# In forward pass:
if self.training_phase == 1:
    return fx  # Just return unconstrained dynamics
```

- V parameters are frozen (`requires_grad = False`)
- Model learns basic dynamics patterns without stability constraints
- Only `fhat` (the dynamics function) parameters are updated

### Phase 2 (Constrained Learning)
```python
# In forward pass:
# Apply full stability constraints using V function
Vx = self.V(x)
gV = torch.autograd.grad([a for a in Vx], [x], create_graph=True, only_inputs=True)[0]
# ... apply constraints and return corrected dynamics
```

- V parameters are unfrozen (`requires_grad = True`)
- Model applies full Lyapunov stability constraints
- Both `fhat` and `V` parameters are optimized

## Usage Examples

### Basic Two-Phase Training
```bash
python train.py \
    --is-two-phase \
    --phase1-ratio 0.4 \
    --epochs 1000 \
    pendulum[n=2] \
    "stabledynamics[latent_space_dim=4,projfn=PSICNN,pendulum_n=2]" \
    weights.pth
```

### Using the Training Script
```bash
./training_scripts/train_pendulum_stable_twophase \
    stable 2 0.1 PSICNN 0.01 0.0 0.01 1e-3 256 0.4
#                                                    ^
#                                            phase1_ratio
```

### Programmatic Phase Switching
```python
# Create model in phase 1
model = Dynamics(fhat, V, alpha=0.1, training_phase=1)

# Train for some epochs...

# Switch to phase 2
model.set_training_phase(2)

# Continue training with constraints...
```

## Key Benefits

1. **Gradual Learning**: Allows the model to first learn basic dynamics patterns before introducing stability constraints

2. **Automatic Parameter Management**: V parameters are automatically frozen/unfrozen based on the training phase

3. **Flexible Phase Ratios**: You can control how much time to spend in each phase with `--phase1-ratio`

4. **Backward Compatibility**: Existing single-phase training continues to work unchanged (defaults to `training_phase=2`)

5. **Separate Logging**: Each phase gets its own TensorBoard logs for better analysis

## Test Results

✓ **V Parameter Freezing**: Confirmed that V parameters are frozen in phase 1 and unfrozen in phase 2  
✓ **Different Outputs**: Phase 1 and phase 2 produce meaningfully different outputs (0.44 L2 difference in test)  
✓ **Argument Parsing**: Command line arguments work correctly  
✓ **Full Integration**: All components work together seamlessly  

## Migration Guide

- **Existing Code**: No changes needed, defaults to single-phase training
- **New Two-Phase Training**: Add `--is-two-phase` flag to your training commands
- **Custom Phase Ratios**: Use `--phase1-ratio` to control the split (0.0 to 1.0)

The implementation successfully addresses the original request for "having 2 forwards" by implementing a phase-aware forward pass that behaves differently based on the training phase.

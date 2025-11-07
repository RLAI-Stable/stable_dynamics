# Mountain Car Dataset Implementation Context

## Task Overview
Implement Mountain Car Continuous dataset support for the stable dynamics codebase, following the same pattern as the existing pendulum dataset.

## Requirements
1. Create `datasets/mountaincar.py` with `build(props)` function
2. Implement Mountain Car dynamics: dpos/dt = vel, dvel/dt = force*0.0015 - 0.0025*cos(3*pos) - vel*0.1
3. Generate 10,000 random state-action pairs: pos∈[-1.2,0.6], vel∈[-0.07,0.07], force∈[-1,1]
4. Cache to `mountaincar-cache/mc-{train|test}.npz`
5. Return PyTorch TensorDataset compatible with existing training loop

## Existing Patterns
From `datasets/pendulum.py`:
- `build(props)` function as entry point
- Check for `test` in props to determine train/test split
- Cache data to disk using `np.savez`
- Return `torch.utils.data.TensorDataset` with X, Y tensors
- Attach helper attributes to dataset: `_mountaincar_gen`, etc.

## Implementation Path
- File: `datasets/mountaincar.py`
- Cache dir: `mountaincar-cache/`
- Integration: Automatic via `util.py` DynamicLoad system

## Key Differences from Pendulum
- Input: 3D [position, velocity, force] vs 2n-D [angles, velocities]
- Output: 2D [dpos/dt, dvel/dt] vs 2n-D derivatives
- No symbolic physics needed - simple closed-form equations
- Simpler dynamics, no SymPy dependency

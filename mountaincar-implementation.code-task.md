# Task: Implement Mountain Car Continuous Dataset for Stable Dynamics

## Description
Add support for the Mountain Car Continuous environment to the stable dynamics codebase. This will enable training stable dynamics models on a control task instead of just pendulum physics simulation.

## Background
The codebase currently supports n-link pendulum dynamics using symbolic physics (SymPy). We want to add Mountain Car Continuous as a simpler control environment to test the stable dynamics approach on a different domain. Mountain Car has a 2D state space (position, velocity) and 1D continuous action space (force), making it a good testbed for learning stable control policies.

## Technical Requirements
1. Create a new dataset module `datasets/mountaincar.py` following the same pattern as `datasets/pendulum.py`
2. Implement the Mountain Car Continuous dynamics equations
3. Generate random state-action pairs for training data
4. Cache the generated dataset to disk
5. Return a PyTorch TensorDataset compatible with the existing training infrastructure

## Dependencies
- Existing `util.py` DynamicLoad system for dataset registration
- Existing `train.py` training loop
- NumPy for dynamics computation
- PyTorch for dataset creation

## Implementation Approach
1. Create `datasets/mountaincar.py` with a `build(props)` function
2. Implement `mountaincar_gradient()` function that computes state derivatives given state-action pairs
3. Use Mountain Car dynamics: 
   - dposition/dt = velocity
   - dvelocity/dt = force * 0.0015 - 0.0025 * cos(3 * position) - velocity * 0.1
4. Generate dataset with random sampling:
   - Position range: [-1.2, 0.6]
   - Velocity range: [-0.07, 0.07]
   - Force range: [-1, 1]
5. Cache to `mountaincar-cache/mc-{train|test}.npz`
6. Start with 10,000 training examples

## Acceptance Criteria

1. **Dataset Module Creation**
   - Given the codebase structure
   - When `datasets/mountaincar.py` is created
   - Then it follows the same pattern as `datasets/pendulum.py` with a `build(props)` function

2. **Dynamics Implementation**
   - Given state-action input of shape [batch, 3] with [position, velocity, force]
   - When `mountaincar_gradient()` is called
   - Then it returns state derivatives of shape [batch, 2] with [dposition/dt, dvelocity/dt]

3. **Dataset Generation**
   - Given no cached data exists
   - When `build(props)` is called
   - Then it generates 10,000 random state-action pairs and their derivatives

4. **Caching**
   - Given dataset is generated
   - When saved to disk
   - Then subsequent calls to `build(props)` load from cache instead of regenerating

5. **Integration**
   - Given the dataset module exists
   - When train.py is called with `mountaincar` as dataset argument
   - Then the DynamicLoad system successfully loads and uses the dataset

6. **Test Dataset Support**
   - Given the `test` property is passed
   - When `build(props)` is called with `test` in props
   - Then a separate test dataset is created and cached

## Metadata
- **Complexity**: Low
- **Labels**: Dataset, Mountain Car, Control, Dynamics
- **Required Skills**: Python, NumPy, PyTorch, Understanding of dynamics systems

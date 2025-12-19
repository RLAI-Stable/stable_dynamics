# Task: Create Mountain Car Rollout Testing and Visualization

## Description
Create rollout testing script and visualization notebook to evaluate and compare baseline vs stable models on Mountain Car. The rollout test simulates long trajectories using the learned dynamics and compares against ground truth physics.

## Background
The codebase has `pendulum_error.py` which performs rollout testing for pendulum models. We need similar functionality for Mountain Car to evaluate:
- Prediction accuracy over long horizons
- Stability of trajectories
- Comparison between baseline and stable models

## Technical Requirements
1. Create `mountaincar_error.py` following the pattern of `pendulum_error.py`
2. Implement trajectory rollout using RK4 integration
3. Compute position and velocity errors over time
4. Save predictions and errors to cache
5. Create `notebooks/mountaincar_results.ipynb` to visualize:
   - Trajectory comparisons (ground truth vs baseline vs stable)
   - Error over time plots
   - Lyapunov function V comparison (true energy vs learned V)
   - V contour plots over state space
   - dV/dt along trajectories to verify stability

## Dependencies
- Existing `pendulum_error.py` as reference
- Trained models in `experiments/mountaincar-comparison1/`
- Mountain Car dynamics from `datasets/mountaincar.py`
- Matplotlib for visualization

## Implementation Approach
1. Adapt `pendulum_error.py` structure for Mountain Car
2. Use fixed action sequences for reproducible rollouts
3. Integrate using RK4 (4th order Runge-Kutta)
4. Compare: ground truth physics vs baseline model vs stable model
5. For stable model, extract learned V function and visualize
6. Compute true Mountain Car energy: E = 0.5*m*v^2 + m*g*height(pos)
   - height(pos) = sin(3*pos) (from terrain shape)
7. Create notebook with clear visualizations comparing true energy vs learned V

## Acceptance Criteria

1. **Rollout Script Creation**
   - Given `mountaincar_error.py` exists
   - When executed with a trained model
   - Then it generates trajectory predictions and saves them

2. **Error Computation**
   - Given ground truth and predicted trajectories
   - When errors are computed
   - Then position and velocity errors are calculated separately

3. **Multiple Model Support**
   - Given baseline and stable model checkpoints
   - When script is run on both
   - Then separate predictions are saved for comparison

4. **Visualization Notebook**
   - Given saved predictions exist
   - When notebook is executed
   - Then it displays trajectory comparisons and error plots

5. **Lyapunov Function Visualization**
   - Given the stable model with learned V function
   - When V is evaluated over state space
   - Then contour plots show the energy landscape

6. **Stability Verification**
   - Given trajectories from stable model
   - When dV/dt is computed along trajectories
   - Then it shows V decreases over time (stability constraint satisfied)

7. **Reproducibility**
   - Given the same initial conditions and actions
   - When rollout is run multiple times
   - Then results are identical

## Metadata
- **Complexity**: Medium
- **Labels**: Evaluation, Rollout, Visualization, Mountain Car
- **Required Skills**: Python, NumPy, Matplotlib, Understanding of dynamics integration

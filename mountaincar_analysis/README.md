# Mountain Car Analysis

Clean analysis framework for comparing stable dynamics models against true Mountain Car physics.

## Structure

- **`analyze_model.py`** - Core analysis logic
  - `MountainCarAnalyzer` class handles all computations
  - Computes energy values and gradients
  - Generates comparison plots
  - Calculates correlation statistics

- **`analysis.ipynb`** - Minimal notebook
  - Just imports and calls the analyzer
  - Easy for LLMs to manipulate
  - Clean visualization output

## Usage

```python
from mountaincar_analysis.analyze_model import MountainCarAnalyzer

# Create analyzer with your model
analyzer = MountainCarAnalyzer(stable_model)

# Get statistics
stats = analyzer.print_summary()

# Generate plots
analyzer.plot_energy_comparison()
analyzer.plot_gradient_comparison()
analyzer.plot_3d_comparison()
```

## What It Analyzes

1. **Energy Functions**
   - True energy E(pos, vel) from corrected physics
   - Learned Lyapunov function V(pos, vel)
   - Correlation between E and V

2. **Gradients**
   - ∂E/∂position vs ∂V/∂position
   - ∂E/∂velocity vs ∂V/∂velocity
   - Gradient magnitude comparisons
   - Correlation of gradient directions

3. **Visualizations**
   - 2D contour plots
   - 3D surface plots
   - Side-by-side comparisons

## Why This Structure?

- **Separation of concerns**: Logic in `.py`, visualization in `.ipynb`
- **LLM-friendly**: Minimal notebook code, easy to modify
- **Reusable**: Import analyzer in other scripts
- **Maintainable**: Changes to analysis logic don't affect notebook structure

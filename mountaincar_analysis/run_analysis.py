#!/usr/bin/env python3
"""
Run Mountain Car model analysis and save visualizations.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from util import DynamicLoad
from mountaincar_analysis.analyze_model import MountainCarAnalyzer


def main():
    # Output directory
    output_dir = Path("mountaincar_analysis/output")
    output_dir.mkdir(exist_ok=True)
    
    print("=" * 70)
    print("MOUNTAIN CAR MODEL ANALYSIS")
    print("=" * 70)
    
    # Load stable model
    print("\n1. Loading stable model...")
    stable_model_loader = DynamicLoad("models")
    
    # Try PSD-REHU first, fall back to PSICNN
    try:
        stable_model_module = stable_model_loader(
            "stabledynamics[latent_space_dim=3,a=0.0,projfn=PSD-REHU,projfn_eps=0.01,hp=64,h=64,mode=standard_v]"
        )
        print("✅ Loaded PSD-REHU model configuration")
    except Exception as e:
        print(f"⚠️  PSD-REHU not available, trying PSICNN: {e}")
        stable_model_module = stable_model_loader(
            "stabledynamics[latent_space_dim=3,a=0.0,projfn=PSICNN,projfn_eps=0.01,hp=64,h=64,mode=standard_v]"
        )
        print("✅ Loaded PSICNN model configuration")
    
    stable_model = stable_model_module.model
    
    # Find the most recent checkpoint automatically
    import glob
    
    checkpoint_patterns = [
        "experiments/mountaincar-*/stable/*.pt",
        "experiments/mountaincar-*/stable/*.pth",
        "training_scripts/experiments/mountaincar-*/stable/*.pt",
        "training_scripts/experiments/mountaincar-*/stable/*.pth",
    ]
    
    all_checkpoints = []
    for pattern in checkpoint_patterns:
        all_checkpoints.extend(glob.glob(pattern))
    
    if all_checkpoints:
        # Sort by modification time, most recent first
        checkpoint_path = max(all_checkpoints, key=lambda p: Path(p).stat().st_mtime)
        stable_model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        stable_model.eval()
        print(f"✅ Loaded most recent checkpoint: {checkpoint_path}")
    else:
        print(f"⚠️  No checkpoints found in experiments/mountaincar-*/stable/")
        print(f"   Using untrained model for testing")
    
    # Create analyzer
    print("\n2. Creating analyzer...")
    analyzer = MountainCarAnalyzer(stable_model, grid_size=100)
    print("✅ Analyzer created")
    
    # Compute statistics
    print("\n3. Computing statistics...")
    stats = analyzer.print_summary()
    
    # Generate plots
    print("\n4. Generating visualizations...")
    
    print("   - Energy comparison (2D)...")
    fig = analyzer.plot_energy_comparison()
    fig.savefig(output_dir / "energy_comparison_2d.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print("   - Energy comparison (3D)...")
    fig = analyzer.plot_3d_comparison()
    fig.savefig(output_dir / "energy_comparison_3d.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print("   - Gradient comparison...")
    fig = analyzer.plot_gradient_comparison()
    fig.savefig(output_dir / "gradient_comparison.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"\n✅ Visualizations saved to {output_dir}/")
    print("\nGenerated files:")
    for f in sorted(output_dir.glob("*.png")):
        print(f"   - {f.name}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()

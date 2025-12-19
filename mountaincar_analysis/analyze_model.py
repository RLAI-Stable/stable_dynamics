"""
Mountain Car Model Analysis

Compares learned stable dynamics model against true Mountain Car physics.
Analyzes both energy functions and their gradients.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
sys.path.append('..')

from models.mountaincar_energy import mountaincar_energy_numpy, mountaincar_energy_gradient_numpy


class MountainCarAnalyzer:
    """Analyzes stable dynamics model vs true Mountain Car physics."""
    
    def __init__(self, stable_model, pos_range=(-1.2, 0.6), vel_range=(-0.07, 0.07), grid_size=150):
        self.model = stable_model
        self.pos_range = pos_range
        self.vel_range = vel_range
        self.grid_size = grid_size
        
        # Create grid
        self.pos_grid = np.linspace(*pos_range, grid_size)
        self.vel_grid = np.linspace(*vel_range, grid_size)
        self.POS, self.VEL = np.meshgrid(self.pos_grid, self.vel_grid)
        
        # Computed values (lazy loaded)
        self._E_true = None
        self._V_learned = None
        self._dE_dpos_true = None
        self._dE_dvel_true = None
        self._dV_dpos_learned = None
        self._dV_dvel_learned = None
    
    @property
    def E_true(self):
        """True energy over grid."""
        if self._E_true is None:
            self._E_true = mountaincar_energy_numpy(self.POS, self.VEL)
        return self._E_true
    
    @property
    def V_learned(self):
        """Learned V function over grid."""
        if self._V_learned is None:
            self._V_learned = np.zeros_like(self.POS)
            for i in range(len(self.pos_grid)):
                for j in range(len(self.vel_grid)):
                    state = torch.tensor([[self.pos_grid[i], self.vel_grid[j], 0.0]], dtype=torch.float32)
                    with torch.no_grad():
                        self._V_learned[j, i] = self.model.V(state).item()
        return self._V_learned
    
    @property
    def gradients_true(self):
        """True energy gradients."""
        if self._dE_dpos_true is None or self._dE_dvel_true is None:
            self._dE_dpos_true, self._dE_dvel_true = mountaincar_energy_gradient_numpy(self.POS, self.VEL)
        return self._dE_dpos_true, self._dE_dvel_true
    
    @property
    def gradients_learned(self):
        """Learned V gradients."""
        if self._dV_dpos_learned is None or self._dV_dvel_learned is None:
            self._dV_dpos_learned = np.zeros_like(self.POS)
            self._dV_dvel_learned = np.zeros_like(self.POS)
            
            for i in range(len(self.pos_grid)):
                for j in range(len(self.vel_grid)):
                    state = torch.tensor([[self.pos_grid[i], self.vel_grid[j], 0.0]], 
                                        dtype=torch.float32, requires_grad=True)
                    V = self.model.V(state)
                    V.backward()
                    self._dV_dpos_learned[j, i] = state.grad[0, 0].item()
                    self._dV_dvel_learned[j, i] = state.grad[0, 1].item()
        
        return self._dV_dpos_learned, self._dV_dvel_learned
    
    def compute_statistics(self):
        """Compute correlation and error statistics."""
        E = self.E_true.flatten()
        V = self.V_learned.flatten()
        
        dE_dpos, dE_dvel = self.gradients_true
        dV_dpos, dV_dvel = self.gradients_learned
        
        stats = {
            'value_correlation': np.corrcoef(E, V)[0, 1],
            'grad_pos_correlation': np.corrcoef(dE_dpos.flatten(), dV_dpos.flatten())[0, 1],
            'grad_vel_correlation': np.corrcoef(dE_dvel.flatten(), dV_dvel.flatten())[0, 1],
            'E_range': (E.min(), E.max()),
            'V_range': (V.min(), V.max()),
            'grad_E_mag_range': (np.sqrt(dE_dpos**2 + dE_dvel**2).min(), 
                                 np.sqrt(dE_dpos**2 + dE_dvel**2).max()),
            'grad_V_mag_range': (np.sqrt(dV_dpos**2 + dV_dvel**2).min(),
                                 np.sqrt(dV_dpos**2 + dV_dvel**2).max()),
        }
        return stats
    
    def plot_energy_comparison(self, figsize=(18, 7)):
        """Plot true energy vs learned V side by side."""
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        levels = 20
        
        # True energy
        c1 = axes[0].contourf(self.POS, self.VEL, self.E_true, levels=levels, cmap='plasma')
        axes[0].contour(self.POS, self.VEL, self.E_true, levels=levels, colors='white', alpha=0.3, linewidths=0.5)
        axes[0].set_xlabel('Position', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Velocity', fontsize=14, fontweight='bold')
        axes[0].set_title('True Energy E', fontsize=16, fontweight='bold')
        axes[0].grid(True, alpha=0.2)
        plt.colorbar(c1, ax=axes[0])
        
        # Learned V
        c2 = axes[1].contourf(self.POS, self.VEL, self.V_learned, levels=levels, cmap='plasma')
        axes[1].contour(self.POS, self.VEL, self.V_learned, levels=levels, colors='white', alpha=0.3, linewidths=0.5)
        axes[1].set_xlabel('Position', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Velocity', fontsize=14, fontweight='bold')
        axes[1].set_title('Learned V', fontsize=16, fontweight='bold')
        axes[1].grid(True, alpha=0.2)
        plt.colorbar(c2, ax=axes[1])
        
        plt.tight_layout()
        return fig
    
    def plot_gradient_comparison(self, figsize=(18, 14)):
        """Plot gradient comparisons."""
        dE_dpos, dE_dvel = self.gradients_true
        dV_dpos, dV_dvel = self.gradients_learned
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # True ∂E/∂pos
        c1 = axes[0, 0].contourf(self.POS, self.VEL, dE_dpos, levels=20, cmap='RdBu_r')
        axes[0, 0].set_title('True ∂E/∂position', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Position')
        axes[0, 0].set_ylabel('Velocity')
        plt.colorbar(c1, ax=axes[0, 0])
        
        # Learned ∂V/∂pos
        c2 = axes[0, 1].contourf(self.POS, self.VEL, dV_dpos, levels=20, cmap='RdBu_r')
        axes[0, 1].set_title('Learned ∂V/∂position', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Position')
        axes[0, 1].set_ylabel('Velocity')
        plt.colorbar(c2, ax=axes[0, 1])
        
        # True ∂E/∂vel
        c3 = axes[1, 0].contourf(self.POS, self.VEL, dE_dvel, levels=20, cmap='RdBu_r')
        axes[1, 0].set_title('True ∂E/∂velocity', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Position')
        axes[1, 0].set_ylabel('Velocity')
        plt.colorbar(c3, ax=axes[1, 0])
        
        # Learned ∂V/∂vel
        c4 = axes[1, 1].contourf(self.POS, self.VEL, dV_dvel, levels=20, cmap='RdBu_r')
        axes[1, 1].set_title('Learned ∂V/∂velocity', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Position')
        axes[1, 1].set_ylabel('Velocity')
        plt.colorbar(c4, ax=axes[1, 1])
        
        plt.tight_layout()
        return fig
    
    def plot_3d_comparison(self, figsize=(18, 7)):
        """Plot 3D surface comparison."""
        fig = plt.figure(figsize=figsize)
        
        # True energy 3D
        ax1 = fig.add_subplot(121, projection='3d')
        surf1 = ax1.plot_surface(self.POS, self.VEL, self.E_true, cmap='plasma', alpha=0.9, edgecolor='none')
        ax1.set_xlabel('Position', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Velocity', fontsize=12, fontweight='bold')
        ax1.set_zlabel('Energy', fontsize=12, fontweight='bold')
        ax1.set_title('True Energy Surface', fontsize=14, fontweight='bold')
        ax1.view_init(elev=25, azim=45)
        fig.colorbar(surf1, ax=ax1, shrink=0.5)
        
        # Learned V 3D
        ax2 = fig.add_subplot(122, projection='3d')
        surf2 = ax2.plot_surface(self.POS, self.VEL, self.V_learned, cmap='plasma', alpha=0.9, edgecolor='none')
        ax2.set_xlabel('Position', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Velocity', fontsize=12, fontweight='bold')
        ax2.set_zlabel('V', fontsize=12, fontweight='bold')
        ax2.set_title('Learned V Surface', fontsize=14, fontweight='bold')
        ax2.view_init(elev=25, azim=45)
        fig.colorbar(surf2, ax=ax2, shrink=0.5)
        
        plt.tight_layout()
        return fig
    
    def print_summary(self):
        """Print analysis summary."""
        stats = self.compute_statistics()
        
        print("=" * 70)
        print("MOUNTAIN CAR MODEL ANALYSIS SUMMARY")
        print("=" * 70)
        
        print(f"\n📊 Value Correlation:")
        print(f"   E vs V: {stats['value_correlation']:.4f}")
        
        print(f"\n📊 Gradient Correlations:")
        print(f"   ∂/∂position: {stats['grad_pos_correlation']:.4f}")
        print(f"   ∂/∂velocity: {stats['grad_vel_correlation']:.4f}")
        
        print(f"\n📏 Value Ranges:")
        print(f"   True E: [{stats['E_range'][0]:.6f}, {stats['E_range'][1]:.6f}]")
        print(f"   Learned V: [{stats['V_range'][0]:.2f}, {stats['V_range'][1]:.2f}]")
        
        print(f"\n📏 Gradient Magnitude Ranges:")
        print(f"   True ||∇E||: [{stats['grad_E_mag_range'][0]:.4f}, {stats['grad_E_mag_range'][1]:.4f}]")
        print(f"   Learned ||∇V||: [{stats['grad_V_mag_range'][0]:.2f}, {stats['grad_V_mag_range'][1]:.2f}]")
        
        print(f"\n✨ ASSESSMENT:")
        if stats['value_correlation'] > 0.9:
            print(f"   ✅ Excellent! V closely matches true energy (r={stats['value_correlation']:.3f})")
        elif stats['value_correlation'] > 0.7:
            print(f"   ⚠️  Good correlation but room for improvement (r={stats['value_correlation']:.3f})")
        else:
            print(f"   ❌ Poor correlation - V doesn't match energy well (r={stats['value_correlation']:.3f})")
        
        if stats['grad_pos_correlation'] > 0.8 and stats['grad_vel_correlation'] > 0.8:
            print(f"   ✅ Gradients are well aligned with true energy gradients")
        else:
            print(f"   ⚠️  Gradient alignment could be improved")
        
        print("\n" + "=" * 70)
        
        return stats

#!/usr/bin/env python3

import subprocess
import sys
import os
from pathlib import Path

def run_experiment():
    """Run a small two-phase training experiment to verify everything works"""
    print("=== Running Two-Phase Training Integration Test ===")
    
    # Change to training_scripts directory
    training_dir = Path("training_scripts")
    if not training_dir.exists():
        print("Error: training_scripts directory not found")
        return False
    
    # Set small parameters for quick test
    env = os.environ.copy()
    
    try:
        # Run the training script with minimal parameters for a quick test
        cmd = [
            "./train_pendulum_stable_twophase",
            "test",      # EXP_ID
            "1",         # N (pendulum)
            "0.0",       # ALPHA
            "NN",        # INNER (use simple NN instead of PSD-REHU)
            "0.01",      # INNER_EPSILON
            "0",         # SMOOTH_V
            "0.005",     # REHU
            "0.01",      # LR (higher learning rate)
            "32",        # BATCH_SIZE (smaller batch)
            "0.6"        # PHASE1_RATIO (60% phase 1, 40% phase 2)
        ]
        
        print(f"Running command: {' '.join(cmd)}")
        print("This will train for 1200 epochs total with two phases...")
        print("Phase 1 (frozen V): ~720 epochs")
        print("Phase 2 (standard V): ~480 epochs")
        print()
        
        # Run in training_scripts directory
        result = subprocess.run(
            cmd,
            cwd=training_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        if result.returncode == 0:
            print("✅ Two-phase training completed successfully!")
            print("Last few lines of output:")
            lines = result.stdout.strip().split('\n')
            for line in lines[-10:]:
                print(f"  {line}")
            return True
        else:
            print("❌ Two-phase training failed!")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Training timed out (took longer than 5 minutes)")
        return False
    except Exception as e:
        print(f"❌ Error running training: {e}")
        return False

if __name__ == "__main__":
    success = run_experiment()
    if success:
        print("\n🎉 Integration test passed! Two-phase training is working correctly.")
    else:
        print("\n💥 Integration test failed.")
        sys.exit(1)

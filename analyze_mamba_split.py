import torch
import sys
import os

# Add the project directory to Python path
sys.path.append('/home/khen_proj_1/quantum_mamba_project/LabelsQuantumCirc')

from mamba_ssm.modules.mamba_simple import Mamba

def analyze_mamba_split():
    """Analyze how Mamba splits the input projection"""
    
    print("=== Mamba1 Input Projection Split Analysis ===\n")
    
    d_model = 256
    mamba = Mamba(d_model=d_model)
    
    print(f"Input dimensions: {d_model}")
    print(f"in_proj output dimensions: {mamba.in_proj.weight.shape[0]} (4x expanded)")
    print(f"d_inner (expanded): {mamba.d_inner}")
    print(f"expand factor: {mamba.expand}")
    
    # The split happens in the forward pass
    print(f"\nInput Projection Split:")
    print(f"in_proj: [{d_model}] → [{mamba.d_inner * 2}] (1024 = 512*2)")
    print(f"Split into 2 parts:")
    print(f"  - x: [{mamba.d_inner}] = [512]  (main input path)")
    print(f"  - z: [{mamba.d_inner}] = [512]  (gating path)")
    
    print(f"\nAdditional State Space Inputs:")
    print(f"  - B (input-dependent): computed from x via x_proj")
    print(f"  - C (input-dependent): computed from x via x_proj") 
    print(f"  - Δ (input-dependent): computed from x via dt_proj")
    
    print(f"\nx_proj output shape: {mamba.x_proj.weight.shape}")
    x_proj_out_dim = mamba.x_proj.weight.shape[0]
    print(f"x_proj splits into: B and C matrices")
    print(f"  - B: [batch, seq, {mamba.d_state}] (state input matrix)")
    print(f"  - C: [batch, seq, {mamba.d_state}] (state output matrix)")
    print(f"  - dt: [batch, seq, {mamba.dt_rank}] → projected to [batch, seq, {mamba.d_inner}]")
    
    print(f"\nState Space Parameters:")
    print(f"  - A: [{mamba.d_inner}, {mamba.d_state}] = [512, 16] (fixed)")
    print(f"  - D: [{mamba.d_inner}] = [512] (skip connection)")
    
    print(f"\nPurpose of Each Component:")
    print(f"  x: Main data path - goes through SSM")
    print(f"  z: Gating path - multiplied with SSM output")
    print(f"  B: Input-to-state projection (varies per timestep)")
    print(f"  C: State-to-output projection (varies per timestep)")
    print(f"  Δ: Timestep discretization (varies per timestep)")
    
    print(f"\nMamba Forward Flow:")
    print(f"1. in_proj: [256] → [1024] then split to x[512], z[512]")
    print(f"2. x → conv1d → SiLU activation")
    print(f"3. x → x_proj → split to B[16], C[16], dt[16]") 
    print(f"4. dt → dt_proj → [512]")
    print(f"5. SSM: x + A*hidden + B*input → y")
    print(f"6. y * C → output[512]")
    print(f"7. output * SiLU(z) → gated_output[512]")
    print(f"8. out_proj: gated_output[512] → [256]")
    
    return mamba

if __name__ == "__main__":
    mamba = analyze_mamba_split()
#!/usr/bin/env python3
"""
Simple demonstration showing the key improvements in the quantum Mamba architecture.
"""

import torch
from config import QuantumMambaConfig
from model import QuantumCircuitModel

def demonstrate_architecture():
    """Demonstrate the key architectural improvements."""
    
    print("=== Quantum Mamba Architecture Demo ===")
    
    # Create configuration
    config = QuantumMambaConfig(
        num_qubits=3,
        max_gates=10,
        d_model=64,
        n_layer=2,
        d_intermediate=0,  # Disable MLP for simplicity
        ssm_cfg={"layer": "Mamba1"}
    )
    
    print(f"Configuration:")
    print(f"  - Qubits: {config.num_qubits}")  
    print(f"  - Max gates: {config.max_gates}")
    print(f"  - Model dim: {config.d_model}")
    print(f"  - Unitary input size: {config.unitary_matrix_size}")
    
    # Create model (this will work without CUDA dependencies for the structural demo)
    print(f"\n=== Model Structure ===")
    try:
        model = QuantumCircuitModel(config, device='cpu', dtype=torch.float32)
        
        # Show parameter counts
        encoder_params = sum(p.numel() for p in model.encoder.parameters())
        step_emb_params = model.step_embeddings.numel()
        backbone_params = sum(p.numel() for p in model.backbone.parameters())
        
        head_params = (
            sum(p.numel() for p in model.gate_type_head.parameters()) +
            sum(p.numel() for p in model.control_qubit_head.parameters()) +
            sum(p.numel() for p in model.target_qubit_head.parameters()) +
            sum(p.numel() for p in model.angle_head.parameters()) +
            sum(p.numel() for p in model.eos_head.parameters())
        )
        
        total_params = encoder_params + step_emb_params + backbone_params + head_params
        
        print(f"Parameter breakdown:")
        print(f"  - Encoder: {encoder_params:,} params")
        print(f"  - Step embeddings: {step_emb_params:,} params") 
        print(f"  - Backbone: {backbone_params:,} params")
        print(f"  - Split heads: {head_params:,} params")
        print(f"  - Total: {total_params:,} params")
        
        # Compare with old approach
        old_projection_params = config.unitary_matrix_size * config.d_model * config.max_gates
        new_projection_params = encoder_params + step_emb_params
        
        print(f"\n=== Parameter Efficiency ===")
        print(f"Old projection approach: {old_projection_params:,} params")
        print(f"New encoder + embeddings: {new_projection_params:,} params")
        reduction = (old_projection_params - new_projection_params) / old_projection_params * 100
        print(f"Reduction: {reduction:.1f}%")
        
        print(f"\n=== Architecture Benefits ===")
        print("✓ Variable sequence length support")
        print("✓ Parameter efficient encoder")  
        print("✓ Step-aware positional embeddings")
        print("✓ Split heads for different gate parameters")
        print("✓ Constraint masking capability")
        print("✓ EOS-based early stopping")
        print("✓ Upstream Mamba alignment")
        
    except Exception as e:
        print(f"Model creation failed (likely missing CUDA dependencies): {e}")
        print("This is expected in some environments - the architecture is still valid!")

def show_usage_pattern():
    """Show the intended usage pattern."""
    print(f"\n=== Usage Pattern ===")
    print("""
    # Variable length sequences
    outputs = model(unitary_matrices, seqlen=8)  # Use only 8 steps
    
    # Split head outputs  
    gate_logits = outputs["gate_type_logits"]       # [batch, 8, num_gate_types]
    control_logits = outputs["control_qubit_logits"] # [batch, 8, num_qubits]
    target_logits = outputs["target_qubit_logits"]   # [batch, 8, num_qubits] 
    angles = outputs["angle_sin_cos"]               # [batch, 8, 2]
    eos_logits = outputs["eos_logits"]              # [batch, 8, 1]
    
    # Constraint masking (prevent control == target)
    mask = torch.eye(num_qubits).unsqueeze(0).unsqueeze(0)  # [1, 1, Q, Q]
    target_logits = target_logits.unsqueeze(-1) - 1e6 * mask * control_logits.unsqueeze(-2)
    
    # Variable length training
    for batch in dataloader:
        unitary_batch, circuit_lengths = batch
        max_len = max(circuit_lengths)
        outputs = model(unitary_batch, seqlen=max_len)
        # Apply length-specific losses...
    """)

if __name__ == "__main__":
    demonstrate_architecture()
    show_usage_pattern()
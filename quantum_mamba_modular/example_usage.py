#!/usr/bin/env python3
"""
Example usage of the improved Quantum Mamba model with variable sequence length support.
"""

import torch
import torch.nn.functional as F
from config import QuantumMambaConfig
from model import QuantumCircuitModel

def create_quantum_circuit_model(
    num_qubits: int = 3,
    max_gates: int = 20,
    d_model: int = 512,
    n_layer: int = 6,
    **kwargs
) -> QuantumCircuitModel:
    config = QuantumMambaConfig(
        d_model=d_model,
        n_layer=n_layer,
        num_qubits=num_qubits,
        max_gates=max_gates,
        **kwargs
    )
    
    device_str = kwargs.pop("device", None)
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cpu':
            print("Warning: CUDA not available, falling back to CPU (may cause errors with Mamba)")
    model = QuantumCircuitModel.from_config(config, device=device, dtype=torch.float32)
    return model.to(device)

def get_model_info(model: QuantumCircuitModel) -> dict:
    config = model.config
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "model_type": "QuantumCircuitModel",
        "architecture": "encoder + step_embeddings + backbone + split_heads",
        "num_qubits": config.num_qubits,
        "max_gates": config.max_gates,
        "d_model": config.d_model,
        "n_layer": config.n_layer,
        "d_intermediate": config.d_intermediate,
        "unitary_input_size": config.unitary_matrix_size,
        "ssm_layer": config.ssm_cfg.get("layer", "Mamba1"),
        "variable_length_support": True,
        "split_heads": ["gate_type", "control_qubit", "target_qubit", "angle", "eos"],
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "parameter_size_mb": total_params * 4 / (1024 * 1024),
    }

def main():
    # Create model with variable length support (using GPU)
    model = create_quantum_circuit_model(
        num_qubits=3,
        max_gates=10,  # Shorter for training demo
        d_model=128,   # Smaller for faster training
        n_layer=2,     # Fewer layers for faster training
        d_intermediate=512,  # Moderate MLP size
        residual_in_fp32=True,  # Better stability
        ssm_cfg={"layer": "Mamba1"}  # Use Mamba1 for stability
    )
    
    print("=== Model Information ===")
    info = get_model_info(model)
    for key, value in info.items():
        print(f"{key}: {value}")
    
    # Training setup
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # Create synthetic training data
    batch_size = 8
    d_max = 2 ** 3  # 8x8 unitary matrices
    unitary_size = 2 * d_max * d_max  # Real + imaginary = 128
    
    print(f"\n=== Training Demo ===")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Unitary input size: {unitary_size}")
    
    # Training loop with variable lengths
    num_epochs = 50  # Reduced for demo
    possible_lengths = [3, 4, 5, 6, 7, 8]  # Different sequence lengths
    length_counts = {length: 0 for length in possible_lengths}  # Track usage
    
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        
        # Generate random training data
        unitary_matrices = torch.randn(batch_size, unitary_size, device=device)
        
        # Choose random sequence length for this batch
        seqlen = torch.randint(min(possible_lengths), max(possible_lengths) + 1, (1,)).item()
        length_counts[seqlen] += 1
        
        # Create synthetic targets based on actual sequence length
        gate_targets = torch.randint(0, model.num_gate_types, (batch_size, seqlen), device=device)
        control_targets = torch.randint(0, model.num_qubits, (batch_size, seqlen), device=device)
        target_targets = torch.randint(0, model.num_qubits, (batch_size, seqlen), device=device)
        
        # Ensure control != target for valid gates
        invalid_mask = control_targets == target_targets
        target_targets[invalid_mask] = (control_targets[invalid_mask] + 1) % model.num_qubits
        
        # Angle targets (random angles converted to sin/cos)
        angle_targets = torch.rand(batch_size, seqlen, device=device) * 2 * 3.14159  # 0 to 2π
        angle_sin_cos_targets = torch.stack([torch.sin(angle_targets), torch.cos(angle_targets)], dim=-1)
        
        # EOS targets (end after random position, ensuring at least 2 steps)
        eos_targets = torch.zeros(batch_size, seqlen, device=device)
        for b in range(batch_size):
            # End randomly between step 2 and seqlen-1
            eos_pos = torch.randint(2, max(3, seqlen), (1,)).item()  
            if eos_pos < seqlen:
                eos_targets[b, eos_pos] = 1.0
        
        # Forward pass with variable sequence length
        outputs = model(unitary_matrices, seqlen=seqlen)
        
        # Compute losses
        gate_loss = F.cross_entropy(
            outputs["gate_type_logits"].view(-1, model.num_gate_types),
            gate_targets.view(-1)
        )
        
        control_loss = F.cross_entropy(
            outputs["control_qubit_logits"].view(-1, model.num_qubits),
            control_targets.view(-1)
        )
        
        target_loss = F.cross_entropy(
            outputs["target_qubit_logits"].view(-1, model.num_qubits),
            target_targets.view(-1)
        )
        
        angle_loss = F.mse_loss(outputs["angle_sin_cos"], angle_sin_cos_targets)
        
        eos_loss = F.binary_cross_entropy_with_logits(
            outputs["eos_logits"].squeeze(-1),
            eos_targets
        )
        
        total_loss = gate_loss + control_loss + target_loss + angle_loss + eos_loss
        
        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Print detailed info every 10 epochs
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                print(f"\n--- Epoch {epoch} ---")
                print(f"Batch sequence length: {seqlen}")
                print(f"Total Loss: {total_loss:.4f}")
                print(f"  Gate Loss: {gate_loss:.4f}")
                print(f"  Control Loss: {control_loss:.4f}")
                print(f"  Target Loss: {target_loss:.4f}")
                print(f"  Angle Loss: {angle_loss:.4f}")
                print(f"  EOS Loss: {eos_loss:.4f}")
                
                # Show predictions vs targets for first sample
                print(f"\nSample 0 Debug Info:")
                gate_pred = outputs["gate_type_logits"][0].argmax(-1)
                control_pred = outputs["control_qubit_logits"][0].argmax(-1)
                target_pred = outputs["target_qubit_logits"][0].argmax(-1)
                angle_pred = outputs["angle_sin_cos"][0]
                eos_pred = torch.sigmoid(outputs["eos_logits"][0].squeeze(-1))
                
                print(f"  Gate predictions:   {gate_pred.tolist()}")
                print(f"  Gate targets:       {gate_targets[0].tolist()}")
                print(f"  Control predictions: {control_pred.tolist()}")
                print(f"  Control targets:     {control_targets[0].tolist()}")
                print(f"  Target predictions:  {target_pred.tolist()}")
                print(f"  Target targets:      {target_targets[0].tolist()}")
                print(f"  Angle predictions:   {angle_pred[0].tolist()}")
                print(f"  Angle targets:       {angle_sin_cos_targets[0][0].tolist()}")
                print(f"  EOS predictions:     {eos_pred.tolist()}")
                print(f"  EOS targets:         {eos_targets[0].tolist()}")
                
                # Accuracy metrics
                gate_acc = (gate_pred == gate_targets[0]).float().mean()
                control_acc = (control_pred == control_targets[0]).float().mean()
                target_acc = (target_pred == target_targets[0]).float().mean()
                
                print(f"\nAccuracies:")
                print(f"  Gate: {gate_acc:.3f}")
                print(f"  Control: {control_acc:.3f}")
                print(f"  Target: {target_acc:.3f}")
                
                # Show length distribution
                print(f"\nLength distribution so far:")
                for length in possible_lengths:
                    percentage = (length_counts[length] / (epoch + 1)) * 100
                    print(f"  Length {length}: {length_counts[length]} batches ({percentage:.1f}%)")
                
                # Parameter statistics
                print(f"\nParameter Statistics:")
                total_grad_norm = 0.0
                param_count = 0
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        grad_norm = param.grad.norm().item()
                        total_grad_norm += grad_norm
                        param_norm = param.norm().item()
                        print(f"  {name:<25} | param_norm: {param_norm:.4f} | grad_norm: {grad_norm:.4f}")
                        param_count += 1
                print(f"  Total gradient norm: {total_grad_norm:.4f}")
                print(f"  Average gradient norm: {total_grad_norm/param_count:.4f}")
                
                # Show some actual parameter values for key components
                print(f"\nKey Parameter Samples:")
                if hasattr(model, 'encoder'):
                    encoder_weights = model.encoder.weight[:3, :5]  # First 3x5 of encoder
                    print(f"  Encoder weights (3x5 sample):")
                    print(f"    {encoder_weights.tolist()}")
                
                step_emb_sample = model.step_embeddings[:3, :5]  # First 3 steps, 5 dims
                print(f"  Step embeddings (3x5 sample):")
                print(f"    {step_emb_sample.tolist()}")
                
                gate_head_weights = model.gate_type_head.weight[:5, :5]  # 5x5 sample
                print(f"  Gate type head weights (5x5 sample):")
                print(f"    {gate_head_weights.tolist()}")
                
    print(f"\n=== Final Evaluation ===")
    model.eval()
    with torch.no_grad():
        # Test variable lengths after training
        test_unitary = torch.randn(2, unitary_size, device=device)
        
        for test_seqlen in [3, 6, 8]:
            outputs = model(test_unitary, seqlen=test_seqlen)
            print(f"\nTest sequence length {test_seqlen}:")
            
            # Show EOS behavior
            eos_probs = torch.sigmoid(outputs["eos_logits"].squeeze(-1))
            eos_positions = (eos_probs > 0.5).float().argmax(dim=1)
            print(f"  EOS positions: {eos_positions.tolist()}")
            print(f"  EOS probs sample 0: {eos_probs[0].tolist()}")
            
            # Show gate type distribution
            gate_probs = F.softmax(outputs["gate_type_logits"][0], dim=-1)
            print(f"  Gate type probs (first few steps): {gate_probs[:3].tolist()}")
            
    # Parameter efficiency comparison
    print(f"\n=== Parameter Efficiency ===")
    old_projection_params = unitary_size * model.d_model * model.max_gates
    new_encoder_params = unitary_size * model.d_model
    new_step_emb_params = model.max_gates * model.d_model
    new_total_params = new_encoder_params + new_step_emb_params
    
    print(f"Old projection parameters: {old_projection_params:,}")
    print(f"New encoder + embeddings: {new_total_params:,}")
    print(f"Parameter reduction: {(old_projection_params - new_total_params) / old_projection_params * 100:.1f}%")

if __name__ == "__main__":
    main()
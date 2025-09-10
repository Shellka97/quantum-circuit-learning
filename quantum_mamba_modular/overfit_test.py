#!/usr/bin/env python3
"""
One-batch overfit test - must-pass test for quantum Mamba model.
Train on a single frozen batch until near-zero loss to verify architecture correctness.
"""

import torch
import torch.nn.functional as F
from config import QuantumMambaConfig
from model import QuantumCircuitModel

def create_quantum_circuit_model(
    num_qubits: int = 3,
    max_gates: int = 20,
    d_model: int = 128,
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
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = QuantumCircuitModel.from_config(config, device=device, dtype=torch.float32)
    return model.to(device)

def main():
    print("=== One-Batch Overfit Test ===")
    print("Training on frozen synthetic data until near-zero loss")
    
    # Create model
    model = create_quantum_circuit_model(
        num_qubits=3,
        max_gates=10,
        d_model=128,
        n_layer=4,
        d_intermediate=512,
        residual_in_fp32=True,
        ssm_cfg={"layer": "Mamba1"}
    )
    
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0)  # Higher LR, no weight decay for overfitting
    
    # Create frozen synthetic dataset
    batch_size = 4  # Smaller batch for easier overfitting
    seqlen = 6      # Fixed sequence length
    d_max = 2 ** 3
    unitary_size = 2 * d_max * d_max
    
    print(f"Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {batch_size}")
    print(f"Sequence length: {seqlen}")
    print(f"Target: Loss < 0.01 (near-zero)")
    
    # Generate FROZEN synthetic data with manual seed
    torch.manual_seed(42)
    unitary_matrices = torch.randn(batch_size, unitary_size, device=device)
    gate_targets = torch.randint(0, model.num_gate_types, (batch_size, seqlen), device=device)
    control_targets = torch.randint(0, model.num_qubits, (batch_size, seqlen), device=device)
    target_targets = torch.randint(0, model.num_qubits, (batch_size, seqlen), device=device)
    
    # Ensure control != target for valid gates
    invalid_mask = control_targets == target_targets
    target_targets[invalid_mask] = (control_targets[invalid_mask] + 1) % model.num_qubits
    
    # Angle targets
    angles = torch.rand(batch_size, seqlen, device=device) * 2 * 3.14159
    angle_sin_cos_targets = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1)
    
    # EOS targets
    eos_targets = torch.zeros(batch_size, seqlen, device=device)
    for b in range(batch_size):
        eos_pos = torch.randint(3, seqlen, (1,)).item()
        if eos_pos < seqlen:
            eos_targets[b, eos_pos] = 1.0
    
    print(f"\nFrozen data created:")
    print(f"Gate targets:\n{gate_targets}")
    print(f"Control targets:\n{control_targets}")
    print(f"Target targets:\n{target_targets}")
    print(f"EOS targets:\n{eos_targets}")
    
    # Training loop - same data every epoch
    num_epochs = 500
    loss_threshold = 0.01
    
    print(f"\n=== Training Loop ===")
    print(f"Epochs: {num_epochs}")
    print(f"Success threshold: loss < {loss_threshold}")
    
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass with SAME data every time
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
        
        # Print progress
        if epoch % 25 == 0 or total_loss < loss_threshold:
            model.eval()
            with torch.no_grad():
                # Check predictions vs targets
                gate_pred = outputs["gate_type_logits"].argmax(-1)
                control_pred = outputs["control_qubit_logits"].argmax(-1)
                target_pred = outputs["target_qubit_logits"].argmax(-1)
                eos_pred = torch.sigmoid(outputs["eos_logits"].squeeze(-1))
                
                # Calculate accuracies
                gate_acc = (gate_pred == gate_targets).float().mean()
                control_acc = (control_pred == control_targets).float().mean()
                target_acc = (target_pred == target_targets).float().mean()
                
                # EOS accuracy (close to target)
                eos_acc = ((eos_pred > 0.5) == (eos_targets > 0.5)).float().mean()
                
                print(f"\nEpoch {epoch:3d}:")
                print(f"  Total Loss: {total_loss:.6f}")
                print(f"    Gate:     {gate_loss:.6f} (acc: {gate_acc:.3f})")
                print(f"    Control:  {control_loss:.6f} (acc: {control_acc:.3f})")
                print(f"    Target:   {target_loss:.6f} (acc: {target_acc:.3f})")
                print(f"    Angle:    {angle_loss:.6f}")
                print(f"    EOS:      {eos_loss:.6f} (acc: {eos_acc:.3f})")
                
                # Show sample predictions vs targets
                print(f"  Sample 0 predictions vs targets:")
                print(f"    Gate:    {gate_pred[0].tolist()} vs {gate_targets[0].tolist()}")
                print(f"    Control: {control_pred[0].tolist()} vs {control_targets[0].tolist()}")
                print(f"    Target:  {target_pred[0].tolist()} vs {target_targets[0].tolist()}")
                print(f"    EOS:     {eos_pred[0].tolist()}")
                print(f"    EOS tgt: {eos_targets[0].tolist()}")
                
                # Success check
                if total_loss < loss_threshold:
                    print(f"\n🎉 SUCCESS! Overfit achieved at epoch {epoch}")
                    print(f"   Loss {total_loss:.6f} < threshold {loss_threshold}")
                    print(f"   Gate accuracy: {gate_acc:.3f}")
                    print(f"   Control accuracy: {control_acc:.3f}")
                    print(f"   Target accuracy: {target_acc:.3f}")
                    print(f"   EOS accuracy: {eos_acc:.3f}")
                    break
                    
                # Progress indicator
                if epoch > 0:
                    progress = min(100, int((loss_threshold - total_loss) / loss_threshold * 100))
                    if progress < 0:
                        progress_bar = "▓" * 20
                        print(f"   Progress: [Loss too high, need more training...]")
                    else:
                        filled = int(progress * 20 / 100)
                        progress_bar = "▓" * filled + "░" * (20 - filled)
                        print(f"   Progress: [{progress_bar}] {progress:3d}%")
    else:
        print(f"\n❌ FAILED: Could not overfit after {num_epochs} epochs")
        print(f"   Final loss: {total_loss:.6f} >= threshold {loss_threshold}")
        print(f"   This suggests a bug in the model or training loop")
    
    print(f"\n=== Overfit Test Complete ===")

if __name__ == "__main__":
    main()
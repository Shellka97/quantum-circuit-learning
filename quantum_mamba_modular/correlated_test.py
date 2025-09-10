#!/usr/bin/env python3
"""
Correlated synthetic data test for quantum Mamba model.
Generate true circuits → compute their unitaries → use circuits as labels.
This tests if the model can learn the actual quantum circuit synthesis task.
"""

import torch
import torch.nn.functional as F
import numpy as np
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

def apply_gate_to_unitary(unitary, gate_type, control_qubit, target_qubit, angle, num_qubits):
    """Apply a quantum gate to a unitary matrix."""
    n = 2 ** num_qubits
    gate_matrix = torch.eye(n, dtype=torch.complex64, device=unitary.device)
    
    if gate_type == 0:  # Pauli-X
        if control_qubit == target_qubit:  # Single-qubit X
            for i in range(n):
                if (i >> target_qubit) & 1 == 0:  # Target qubit is 0
                    j = i | (1 << target_qubit)    # Flip target qubit
                    gate_matrix[i, i] = 0
                    gate_matrix[j, j] = 0
                    gate_matrix[i, j] = 1
                    gate_matrix[j, i] = 1
        else:  # CNOT
            for i in range(n):
                if (i >> control_qubit) & 1 == 1:  # Control qubit is 1
                    if (i >> target_qubit) & 1 == 0:  # Target qubit is 0
                        j = i | (1 << target_qubit)    # Flip target qubit
                        gate_matrix[i, i] = 0
                        gate_matrix[j, j] = 0
                        gate_matrix[i, j] = 1
                        gate_matrix[j, i] = 1
                        
    elif gate_type == 1:  # Pauli-Y
        if control_qubit == target_qubit:  # Single-qubit Y
            for i in range(n):
                if (i >> target_qubit) & 1 == 0:  # Target qubit is 0
                    j = i | (1 << target_qubit)    # Flip target qubit
                    gate_matrix[i, i] = 0
                    gate_matrix[j, j] = 0
                    gate_matrix[i, j] = -1j
                    gate_matrix[j, i] = 1j
                        
    elif gate_type == 2:  # Pauli-Z
        if control_qubit == target_qubit:  # Single-qubit Z
            for i in range(n):
                if (i >> target_qubit) & 1 == 1:  # Target qubit is 1
                    gate_matrix[i, i] = -1
                        
    elif gate_type == 3:  # Hadamard
        if control_qubit == target_qubit:  # Single-qubit H
            sqrt2_inv = 1.0 / torch.sqrt(torch.tensor(2.0))
            for i in range(n):
                if (i >> target_qubit) & 1 == 0:  # Target qubit is 0
                    j = i | (1 << target_qubit)    # Target qubit is 1
                    gate_matrix[i, i] = sqrt2_inv
                    gate_matrix[j, j] = sqrt2_inv
                    gate_matrix[i, j] = sqrt2_inv
                    gate_matrix[j, i] = -sqrt2_inv
                        
    elif gate_type == 4:  # Rotation around Z (RZ)
        if control_qubit == target_qubit:  # Single-qubit RZ
            angle_tensor = torch.tensor(angle, device=unitary.device)
            cos_half = torch.cos(angle_tensor / 2)
            sin_half = torch.sin(angle_tensor / 2)
            for i in range(n):
                if (i >> target_qubit) & 1 == 0:  # Target qubit is 0
                    gate_matrix[i, i] = cos_half - 1j * sin_half
                else:  # Target qubit is 1
                    gate_matrix[i, i] = cos_half + 1j * sin_half
    
    # For other gate types, return identity (no-op)
    return torch.matmul(gate_matrix, unitary)

def generate_correlated_data(batch_size, num_qubits, max_gates, num_gate_types, device):
    """Generate circuits and their corresponding unitary matrices."""
    n = 2 ** num_qubits
    
    # Start with identity matrices
    unitaries = torch.eye(n, dtype=torch.complex64, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    
    # Store circuit information
    circuits = []
    
    for b in range(batch_size):
        # Random circuit length between 3 and max_gates
        circuit_length = torch.randint(3, max_gates + 1, (1,)).item()
        
        gate_types = []
        control_qubits = []
        target_qubits = []
        angles = []
        
        # Generate random circuit
        for step in range(circuit_length):
            # Random gate type (simplified to first 5 types)
            gate_type = torch.randint(0, min(5, num_gate_types), (1,)).item()
            
            # Random qubits
            if gate_type in [0] and torch.rand(1) < 0.5:  # 50% chance for CNOT instead of single X
                control_qubit = torch.randint(0, num_qubits, (1,)).item()
                target_qubit = torch.randint(0, num_qubits, (1,)).item()
                while target_qubit == control_qubit:
                    target_qubit = torch.randint(0, num_qubits, (1,)).item()
            else:  # Single-qubit gate
                qubit = torch.randint(0, num_qubits, (1,)).item()
                control_qubit = qubit
                target_qubit = qubit
            
            # Random angle for rotation gates
            angle = torch.rand(1).item() * 2 * np.pi
            
            # Apply gate to unitary
            unitaries[b] = apply_gate_to_unitary(
                unitaries[b], gate_type, control_qubit, target_qubit, angle, num_qubits
            )
            
            gate_types.append(gate_type)
            control_qubits.append(control_qubit)
            target_qubits.append(target_qubit)
            angles.append(angle)
        
        circuits.append({
            'length': circuit_length,
            'gate_types': gate_types,
            'control_qubits': control_qubits, 
            'target_qubits': target_qubits,
            'angles': angles
        })
    
    # Convert unitaries to real-valued input (flatten real and imaginary parts)
    unitary_flat = torch.zeros(batch_size, 2 * n * n, device=device)
    for b in range(batch_size):
        real_part = unitaries[b].real.flatten()
        imag_part = unitaries[b].imag.flatten()
        unitary_flat[b] = torch.cat([real_part, imag_part])
    
    return unitary_flat, circuits

def circuits_to_tensors(circuits, max_gates, num_gate_types, num_qubits, device):
    """Convert circuit list to tensor format for training."""
    batch_size = len(circuits)
    
    # Pad all circuits to max_gates length
    gate_targets = torch.zeros(batch_size, max_gates, dtype=torch.long, device=device)
    control_targets = torch.zeros(batch_size, max_gates, dtype=torch.long, device=device)
    target_targets = torch.zeros(batch_size, max_gates, dtype=torch.long, device=device)
    angle_sin_cos_targets = torch.zeros(batch_size, max_gates, 2, device=device)
    eos_targets = torch.zeros(batch_size, max_gates, device=device)
    lengths = []
    
    for b, circuit in enumerate(circuits):
        length = circuit['length']
        lengths.append(length)
        
        # Fill in actual circuit data
        for i in range(length):
            gate_targets[b, i] = circuit['gate_types'][i]
            control_targets[b, i] = circuit['control_qubits'][i]
            target_targets[b, i] = circuit['target_qubits'][i]
            angle = circuit['angles'][i]
            angle_sin_cos_targets[b, i, 0] = np.sin(angle)
            angle_sin_cos_targets[b, i, 1] = np.cos(angle)
        
        # Set EOS at the end of circuit
        if length < max_gates:
            eos_targets[b, length] = 1.0
        
        # Pad remaining positions with default values (identity-like)
        for i in range(length, max_gates):
            gate_targets[b, i] = 0  # Default gate type
            control_targets[b, i] = 0  # Default control
            target_targets[b, i] = 0  # Default target
            # angle_sin_cos_targets already initialized to zeros
    
    return gate_targets, control_targets, target_targets, angle_sin_cos_targets, eos_targets, lengths

def main():
    print("=== One-Batch Overfit Test (Correlated) ===")
    print("Training on ONE FROZEN mini-batch of real circuit→unitary pairs")
    
    # Create model
    model = create_quantum_circuit_model(
        num_qubits=3,
        max_gates=8,  # Smaller for easier learning
        d_model=256,
        n_layer=4,
        d_intermediate=1024,
        residual_in_fp32=True,
        ssm_cfg={"layer": "Mamba1"}
    )
    
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    batch_size = 16
    num_epochs = 500  # More epochs for overfit testing
    
    print(f"Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {batch_size}")
    print(f"Max circuit length: {model.max_gates}")
    
    # Generate ONE FROZEN batch of correlated data (outside the training loop)
    print(f"\n=== Generating Frozen Training Batch ===")
    unitary_matrices, circuits = generate_correlated_data(
        batch_size, model.num_qubits, model.max_gates, model.num_gate_types, device
    )
    
    # Convert circuits to tensor format (this batch will be reused every epoch)
    gate_targets, control_targets, target_targets, angle_sin_cos_targets, eos_targets, lengths = circuits_to_tensors(
        circuits, model.max_gates, model.num_gate_types, model.num_qubits, device
    )
    
    eos_pos_targets = torch.tensor(lengths, device=device, dtype=torch.long) - 1  # [B], 0-indexed

    
    # Show the frozen batch details
    print(f"Frozen batch created with {batch_size} circuit→unitary pairs")
    length_counts = {}
    for length in lengths:
        length_counts[length] = length_counts.get(length, 0) + 1
    print(f"Circuit length distribution: {dict(sorted(length_counts.items()))}")
    
    # Show a few example circuits from the frozen batch
    print("\nExample circuits in frozen batch:")
    for i in range(min(3, batch_size)):
        actual_length = lengths[i]
        print(f"  Circuit {i} (length {actual_length}): gates={circuits[i]['gate_types'][:actual_length]}")
    
    print(f"\n=== Training on Frozen Batch (Overfit Test) ===")
    
    for epoch in range(num_epochs):
        model.train()
        
        optimizer.zero_grad()
        
        # Forward pass on the SAME frozen batch every epoch
        outputs = model(unitary_matrices, seqlen=model.max_gates)
        
        # Compute losses (only on valid circuit portions)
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
        
        # eos_loss = F.binary_cross_entropy_with_logits(
        #     outputs["eos_logits"].squeeze(-1),
        #     eos_targets
        # )
        
        eos_loss = F.cross_entropy(outputs["eos_logits"], eos_pos_targets)

        
        total_loss = gate_loss + control_loss + target_loss + angle_loss + eos_loss
        
        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Enhanced logging for overfit tracking
        if epoch % 25 == 0 or epoch < 10 or (epoch < 50 and epoch % 5 == 0):
            model.eval()
            with torch.no_grad():
                # Calculate accuracies on frozen batch
                gate_pred = outputs["gate_type_logits"].argmax(-1)
                control_pred = outputs["control_qubit_logits"].argmax(-1)
                target_pred = outputs["target_qubit_logits"].argmax(-1)
                #eos_pred = torch.sigmoid(outputs["eos_logits"].squeeze(-1))
                
                eos_pred_pos = outputs["eos_logits"].argmax(-1)  # [B]
                eos_acc = (eos_pred_pos == eos_pos_targets).float().mean()

                gate_acc = (gate_pred == gate_targets).float().mean()
                control_acc = (control_pred == control_targets).float().mean()
                target_acc = (target_pred == target_targets).float().mean()
                #eos_acc = ((eos_pred > 0.5) == (eos_targets > 0.5)).float().mean()
                
                print(f"\n--- OVERFIT EPOCH {epoch:3d} ---")
                print(f"  TOTAL LOSS: {total_loss:.6f}")
                print(f"    Gate:     {gate_loss:.6f} (acc: {gate_acc:.4f})")
                print(f"    Control:  {control_loss:.6f} (acc: {control_acc:.4f})")
                print(f"    Target:   {target_loss:.6f} (acc: {target_acc:.4f})")
                print(f"    Angle:    {angle_loss:.6f}")
                print(f"    EOS:      {eos_loss:.6f} (acc: {eos_acc:.4f})")
                                
                # Check for near-perfect overfitting
                if total_loss < 0.01:
                    print(f"  🎯 NEAR-PERFECT OVERFIT ACHIEVED! Loss < 0.01")
                elif total_loss < 0.1:
                    print(f"  📈 Good overfitting progress: Loss < 0.1")
                
                # Detailed accuracy per circuit in batch (for first few epochs)
                if epoch <= 50 and epoch % 25 == 0:
                    print(f"  Per-circuit perfect prediction count:")
                    perfect_circuits = 0
                    for i in range(batch_size):
                        actual_length = lengths[i]
                        # Check if entire circuit is predicted correctly
                        gate_correct = (gate_pred[i, :actual_length] == gate_targets[i, :actual_length]).all()
                        control_correct = (control_pred[i, :actual_length] == control_targets[i, :actual_length]).all()
                        target_correct = (target_pred[i, :actual_length] == target_targets[i, :actual_length]).all()
                        
                        if gate_correct and control_correct and target_correct:
                            perfect_circuits += 1
                            if i < 3:  # Show first 3 perfect ones
                                print(f"    ✅ Circuit {i}: PERFECT")
                        elif i < 3:  # Show first 3 imperfect ones
                            print(f"    ❌ Circuit {i}: gates={gate_correct}, ctrl={control_correct}, tgt={target_correct}")
                    
                    print(f"    Perfect circuits: {perfect_circuits}/{batch_size} ({100*perfect_circuits/batch_size:.1f}%)")
                
                # Show one detailed example every 50 epochs
                if epoch % 50 == 0:
                    idx = 0
                    actual_length = lengths[idx]
                    print(f"  Detailed Example - Circuit {idx} (length {actual_length}):")
                    print(f"    True gates:   {gate_targets[idx, :actual_length].tolist()}")
                    print(f"    Pred gates:   {gate_pred[idx, :actual_length].tolist()}")
                    print(f"    True control: {control_targets[idx, :actual_length].tolist()}")
                    print(f"    Pred control: {control_pred[idx, :actual_length].tolist()}")
                    print(f"    True target:  {target_targets[idx, :actual_length].tolist()}")
                    print(f"    Pred target:  {target_pred[idx, :actual_length].tolist()}")
                    
                    # EOS prediction
                    #eos_pos = (eos_pred[idx] > 0.5).nonzero()
                    #true_eos = (eos_targets[idx] > 0.5).nonzero()
                    #print(f"    Predicted EOS: {eos_pos.flatten().tolist()}")
                    #print(f"    True EOS:      {true_eos.flatten().tolist()}")
                    print(f"    EOS pos (pred): {eos_pred_pos[idx].item()} | (true): {(eos_pos_targets[idx]).item()}")

        # Quick progress indicator for other epochs
        elif epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: Loss = {total_loss:.6f}")
    
    print(f"\n=== One-Batch Overfit Test Complete ===")
    print("Model trained on the SAME frozen mini-batch for all epochs!")
    print(f"Final loss: {total_loss:.6f}")
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        outputs = model(unitary_matrices, seqlen=model.max_gates)
        gate_pred = outputs["gate_type_logits"].argmax(-1)
        control_pred = outputs["control_qubit_logits"].argmax(-1)
        target_pred = outputs["target_qubit_logits"].argmax(-1)
        
        # Count perfect circuits
        perfect_circuits = 0
        for i in range(batch_size):
            actual_length = lengths[i]
            gate_correct = (gate_pred[i, :actual_length] == gate_targets[i, :actual_length]).all()
            control_correct = (control_pred[i, :actual_length] == control_targets[i, :actual_length]).all()
            target_correct = (target_pred[i, :actual_length] == target_targets[i, :actual_length]).all()
            
            if gate_correct and control_correct and target_correct:
                perfect_circuits += 1
        
        print(f"\nFinal Result: {perfect_circuits}/{batch_size} circuits predicted perfectly ({100*perfect_circuits/batch_size:.1f}%)")
        
        if perfect_circuits == batch_size:
            print("🎉 COMPLETE OVERFIT SUCCESS! All circuits predicted perfectly!")
        elif perfect_circuits >= batch_size * 0.8:
            print("🎯 Excellent overfit: >80% circuits perfect")
        elif perfect_circuits >= batch_size * 0.5:
            print("📈 Good overfit: >50% circuits perfect")
        else:
            print("⚠️  Incomplete overfit: <50% circuits perfect")

if __name__ == "__main__":
    main()
import torch
import sys
import os

# Add the project directory to Python path
sys.path.append('/home/khen_proj_1/quantum_mamba_project/LabelsQuantumCirc')

from Model import QuantumCircuitModel

def count_parameters(model):
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def analyze_model_architecture():
    # Model configuration (from the code analysis)
    d_model = 256  # assuming typical value
    num_qubits = 4  # assuming typical value for demo
    num_gates = 10  # from the code
    
    print("=== Quantum Circuit Model Architecture Analysis ===\n")
    
    # Create model instance
    model = QuantumCircuitModel(d_model=d_model, num_qubits=num_qubits, num_gates=num_gates)
    
    print("Model Components:")
    print("-" * 50)
    
    # Input dimensions
    d_max = 2 ** num_qubits
    input_dim = 2 * (d_max * d_max)
    print(f"Input dimension: {input_dim} (2 * {d_max}²)")
    print(f"  - Based on {num_qubits} qubits")
    print(f"  - Unitary matrix size: {d_max}x{d_max}")
    print(f"  - Real + Imaginary parts: 2 * {d_max * d_max}")
    
    # Architecture breakdown
    print(f"\n1. Input Layer (fc_in):")
    fc_in_params = input_dim * (d_model * num_gates) + (d_model * num_gates)
    print(f"   - Linear({input_dim} → {d_model * num_gates})")
    print(f"   - Parameters: {fc_in_params:,}")
    
    print(f"\n2. Mamba Backbone (MixerModel):")
    print(f"   - d_model: {d_model}")
    print(f"   - n_layer: 2")
    print(f"   - SSM layer: Mamba1")
    print(f"   - No MLP (d_intermediate = 0)")
    print(f"   - No attention layers")
    
    # Count backbone parameters
    backbone_params = count_parameters(model.backbone)
    print(f"   - Parameters: {backbone_params:,}")
    
    # Output dimensions
    output_dim_per_gate = 10 + 2 * num_qubits + 3  # num_gate_types + 2*num_qubits + 3
    print(f"\n3. Output Layer (fc_out):")
    fc_out_params = d_model * output_dim_per_gate + output_dim_per_gate
    print(f"   - Linear({d_model} → {output_dim_per_gate})")
    print(f"   - Output per gate: {output_dim_per_gate}")
    print(f"     * Gate types: 10")
    print(f"     * Qubit positions: {2 * num_qubits}")
    print(f"     * Additional: 3")
    print(f"   - Parameters: {fc_out_params:,}")
    
    print(f"\n4. Dropout:")
    print(f"   - p = 0.05")
    print(f"   - No parameters")
    
    # Total parameters
    total_params = count_parameters(model)
    print(f"\n" + "="*50)
    print(f"TOTAL PARAMETERS: {total_params:,}")
    print(f"="*50)
    
    # Data flow
    print(f"\nData Flow:")
    print(f"  Input: [batch, {input_dim}] (flattened unitary matrix)")
    print(f"  fc_in: [batch, {d_model * num_gates}]")
    print(f"  reshape: [batch, {num_gates}, {d_model}]")
    print(f"  backbone: [batch, {num_gates}, {d_model}]")
    print(f"  fc_out: [batch, {num_gates}, {output_dim_per_gate}]")
    
    return model, total_params

if __name__ == "__main__":
    try:
        model, total_params = analyze_model_architecture()
        print(f"\n✅ Analysis complete!")
        print(f"📊 Model has {total_params:,} trainable parameters")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Note: This analysis uses typical values for d_model and num_qubits")
        print("Actual values may differ based on your specific configuration")
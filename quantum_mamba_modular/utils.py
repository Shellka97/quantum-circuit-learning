import torch
from config import QuantumMambaConfig
from model import QuantumCircuitModel


def create_quantum_circuit_model(
    num_qubits: int = 3,
    max_gates: int = 20,
    d_model: int = 512,
    n_layer: int = 6,
    **kwargs
) -> QuantumCircuitModel:
    """
    Create a QuantumCircuitModel with sensible defaults and variable length support.
    
    Args:
        num_qubits: Number of qubits in the quantum system
        max_gates: Maximum number of gates (supports variable lengths up to this)
        d_model: Hidden dimension of the model
        n_layer: Number of Mamba layers
        **kwargs: Additional configuration parameters
    
    Returns:
        QuantumCircuitModel instance
    
    Example:
        >>> model = create_quantum_circuit_model(num_qubits=4, max_gates=25)
        >>> # Variable length forward pass
        >>> output = model(unitary_matrices, seqlen=10)  # Use only 10 steps
        >>> gate_logits = output["gate_type_logits"]  # [batch, 10, num_gate_types]
    """
    config = QuantumMambaConfig(
        d_model=d_model,
        n_layer=n_layer,
        num_qubits=num_qubits,
        max_gates=max_gates,
        **kwargs
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return QuantumCircuitModel.from_config(config, device=device, dtype=torch.float32)


def get_model_info(model: QuantumCircuitModel) -> dict:
    """
    Get detailed information about a QuantumCircuitModel.
    
    Args:
        model: QuantumCircuitModel instance
        
    Returns:
        Dictionary with model information
    """
    config = model.config
    
    # Count parameters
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
        "parameter_size_mb": total_params * 4 / (1024 * 1024),  # Assuming float32
    }
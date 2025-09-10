from dataclasses import dataclass
from typing import Optional


@dataclass
class QuantumMambaConfig:
    """Configuration class for Quantum Mamba models."""
    
    # Model architecture
    d_model: int = 512
    n_layer: int = 6
    d_intermediate: int = 0  # 0 disables MLP (try 4*d_model for GatedMLP)
    
    # Quantum-specific parameters
    num_qubits: int = 3
    max_gates: int = 20  # Maximum sequence length for step embeddings
    num_gate_types: int = 10
    
    # SSM configuration
    ssm_cfg: Optional[dict] = None
    
    # Attention configuration (optional)
    attn_layer_idx: Optional[list] = None
    attn_cfg: Optional[dict] = None
    
    # Normalization
    norm_epsilon: float = 1e-5
    rms_norm: bool = False
    
    # Training configuration
    initializer_cfg: Optional[dict] = None
    fused_add_norm: bool = False
    residual_in_fp32: bool = False
    device: Optional[str] = None
    dtype: Optional[str] = None
    dropout: float = 0.0  # Dropout rate for regularization
    
    # Encoder configuration for sophisticated unitary encoder
    encoder_config: Optional[dict] = None
    
    def __post_init__(self):
        """Initialize default values for optional parameters."""
        if self.ssm_cfg is None:
            self.ssm_cfg = {"layer": "Mamba2"}  # Default to Mamba2 for better performance
        if self.attn_layer_idx is None:
            self.attn_layer_idx = []
        if self.attn_cfg is None:
            self.attn_cfg = {}
        if self.encoder_config is None:
            self.encoder_config = {
                'num_heads': 8,
                'transformer_depths': [4, 4],
                'dropout': 0.1
            }
        
        # Guard fused operations based on availability
        if self.fused_add_norm:
            try:
                from mamba_ssm.ops.triton.layer_norm import layer_norm_fn, rms_norm_fn
                if layer_norm_fn is None or rms_norm_fn is None:
                    self.fused_add_norm = False
            except ImportError:
                self.fused_add_norm = False
    
    @property
    def unitary_matrix_size(self) -> int:
        """Calculate flattened unitary matrix input size."""
        d_max = 2 ** self.num_qubits
        return 2 * (d_max * d_max)  # Real and imaginary parts
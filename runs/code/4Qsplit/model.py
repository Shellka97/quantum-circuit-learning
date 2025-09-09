# model.py




# model.py
"""
Models and Schedulers with Custom Mamba Mixer
----------------------------------------------
- CustomMambaBlock: Full implementation of selective state space model
- CustomMamba: Multi-layer Mamba using custom blocks
- ResidualFFN: small pre-norm residual MLP used after the sequence block
- QuantumCircuitModel: Custom Mamba-based sequence regressor over gate rows
- WarmupCosine: linear warmup + cosine decay LR schedule

Env flags
---------
- DEBUG_EVERY_FORWARD=1  -> log model tensor shapes on first forward (or every forward)
- AMP_DTYPE: exported here for train scripts (set to None to fully disable AMP)
"""

from __future__ import annotations

import os
import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from qutils import MAX_GATES

# Mixed precision knobs (importable by train.py)
from torch.amp import GradScaler, autocast  # re-exported for convenience  # noqa: F401
AMP_DTYPE = torch.bfloat16  # set to None in train.py to disable mixed precision

# Debug toggle
DEBUG_EVERY_FORWARD: bool = bool(int(os.getenv("DEBUG_EVERY_FORWARD", "0")))

logger = logging.getLogger(__name__)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)


# ------------------------ Custom Mamba Mixer Implementation ------------------------ #
class CustomMambaBlock(nn.Module):
    """
    Custom implementation of Mamba block with selective state space model.
    This is the core "mixer" that handles selective information processing.
    
    Key Components:
    - Selective SSM: Input-dependent parameters (B, C, delta)
    - Gating mechanism: Controls information flow
    - 1D convolution: Local context modeling
    - Linear complexity: O(n) scaling vs O(n²) for attention
    """
    def __init__(self, d_model: int, d_state: int = 16, expand_factor: int = 2, 
                 d_conv: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand_factor
        self.d_conv = d_conv
        
        # Pre-normalization for stability
        self.norm = nn.LayerNorm(d_model)
        
        # Input projections for gating mechanism
        # This creates two streams: one for processing, one for gating
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # 1D Convolution for local dependencies (like n-grams in text)
        # For quantum circuits, this captures local gate interactions
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding='same',  # PyTorch 'same' padding preserves sequence length
            groups=self.d_inner  # Depthwise convolution for efficiency
        )
        
        # Selective SSM parameters - THE KEY INNOVATION
        # These parameters are functions of the input (selective)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)  # Generates B, C
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)  # Generates delta
        
        # Fixed A matrix - controls the "memory" dynamics
        # Initialized following S4/Mamba conventions for stability
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))  # Log space for numerical stability
        
        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights properly
        self._init_weights()
        
    def _init_weights(self) -> None:
        """Initialize weights following Mamba conventions for stable training"""
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.xavier_uniform_(self.x_proj.weight)
        nn.init.xavier_uniform_(self.dt_proj.weight)
        nn.init.constant_(self.dt_proj.bias, 1.0)  # Encourage learning initially
        nn.init.xavier_uniform_(self.out_proj.weight)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass implementing selective state space mixing
        
        Args:
            x: (batch_size, seq_len, d_model) - sequence of gate representations
        
        Returns:
            output: (batch_size, seq_len, d_model) - mixed representations
        """
        batch_size, seq_len, d_model = x.shape
        residual = x
        
        # Step 1: Pre-normalization
        x = self.norm(x)
        
        # Step 2: Input projection and gating split
        x_and_res = self.in_proj(x)  # [B, L, d_inner * 2]
        x, res = x_and_res.split(self.d_inner, dim=-1)
        
        # Step 3: Local context via 1D convolution
        # This is like modeling "gate neighborhoods" in quantum circuits
        x = x.transpose(1, 2)  # [B, d_inner, L] for conv1d
        x = self.conv1d(x)
        x = x.transpose(1, 2)  # Back to [B, L, d_inner]
        
        # Step 4: Activation
        x = F.silu(x)  # SiLU/Swish activation
        
        # Step 5: CORE SELECTIVE SSM - The heart of the mixer
        y = self.selective_ssm(x)
        
        # Step 6: Gating mechanism - element-wise modulation
        y = y * F.silu(res)
        
        # Step 7: Output projection and residual connection
        output = self.out_proj(y)
        output = self.dropout(output)
        
        return output + residual
    
    def selective_ssm(self, x: torch.Tensor) -> torch.Tensor:
        """
        The core selective state space model computation.
        This is where the "mixing" magic happens.
        
        Key insight: Parameters B, C, delta are functions of the input,
        allowing the model to selectively focus on relevant information.
        
        Args:
            x: (batch_size, seq_len, d_inner)
        Returns:
            output: (batch_size, seq_len, d_inner)
        """
        batch_size, seq_len, d_inner = x.shape
        
        # Generate input-dependent parameters (SELECTIVITY)
        x_dbl = self.x_proj(x)  # [B, L, d_state * 2]
        B, C = x_dbl.split([self.d_state, self.d_state], dim=-1)
        
        # Delta controls how much new information to incorporate at each step
        delta = F.softplus(self.dt_proj(x))  # [B, L, d_inner]
        
        # A matrix controls forgetting/memory (fixed, learned during training)
        A = -torch.exp(self.A_log.float())  # [d_inner, d_state]
        
        # Discretize the continuous-time system using zero-order hold
        deltaA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)
        
        # Run the state space recurrence - this is the mixing process
        h = torch.zeros(batch_size, d_inner, self.d_state, device=x.device, dtype=x.dtype)
        outputs = []
        
        for t in range(seq_len):
            # State evolution: h[t] = A * h[t-1] + B * x[t]
            h = deltaA[:, t] * h + deltaB[:, t] * x[:, t].unsqueeze(-1)
            
            # Output generation: y[t] = C * h[t]
            y = torch.sum(h * C[:, t].unsqueeze(1), dim=-1)  # [B, d_inner]
            outputs.append(y)
        
        return torch.stack(outputs, dim=1)  # [B, L, d_inner]


class CustomMamba(nn.Module):
    """
    Multi-layer Mamba using custom mixer blocks.
    Each layer provides another level of selective mixing.
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, 
                 expand: int = 2, n_layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.layers = nn.ModuleList([
            CustomMambaBlock(d_model, d_state, expand, d_conv, dropout) 
            for _ in range(n_layers)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all Mamba mixer layers
        Each layer refines the selective processing
        """
        for layer in self.layers:
            x = layer(x)
        return x


# ------------------------ Blocks ------------------------ #
class ResidualFFN(nn.Module):
    """
    LayerNorm -> GELU MLP -> residual add. 
    Provides non-linear processing complementary to the selective mixing.
    """
    def __init__(self, d_model: int, mult: int = 4, p_drop: float = 0.3) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * mult),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(d_model * mult, d_model),
            nn.Dropout(p_drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


# ------------------------ Model ------------------------ #
class QuantumCircuitModel(nn.Module):
    """
    Quantum Circuit Model using Custom Mamba Mixer
    
    Input:  x [B, d_state]  (flattened [real; imag] unitary)
    Output: y [B, MAX_GATES*4] where each row is [gate_id, qubit, angle_norm, target]

    Pipeline
    --------
    1) LayerNorm(d_state) - normalize input unitary data
    2) Linear(d_state -> L*d_model) - project to sequence tokens
    3) Reshape to [B, L, d_model] - create sequence format
    4) Custom Mamba mixer - selective state space processing
    5) LayerNorm + ResidualFFN - stabilization + non-linear processing
    6) Linear(d_model -> 4) per row - generate gate parameters
    7) Apply constraints (tanh on angles)

    Key Innovation
    --------------
    Uses custom Mamba mixer instead of imported mamba_ssm, providing:
    - Full control over selective mechanism
    - Ability to modify for quantum-specific constraints
    - Educational visibility into the mixing process
    - Linear O(n) complexity for long sequences
    """
    def __init__(
        self,
        d_state: int,
        train_gates: int,
        mamba_d_model: int = 1024,
        mamba_d_state: int = 128,
        mamba_layers: int = 2,
        d_conv: int = 4,
        expand: int = 2,
        p_drop: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_gates = int(train_gates)
        self.out_per_gate = 4
        self.d_model = mamba_d_model
        self.mamba_layers = mamba_layers

        # Step 1: Input normalization and projection
        self.in_norm = nn.LayerNorm(d_state)
        self.fc_in = nn.Linear(d_state, self.num_gates * mamba_d_model)
        
        # Step 2: Custom Mamba mixer (replaces mamba_ssm.Mamba)
        self.mamba = CustomMamba(
            d_model=mamba_d_model, 
            d_state=mamba_d_state,
            d_conv=d_conv, 
            expand=expand, 
            n_layers=mamba_layers,
            dropout=p_drop
        )
        
        # Step 3: Post-processing
        self.post_mb_norm = nn.LayerNorm(mamba_d_model)
        self.block = ResidualFFN(mamba_d_model, mult=4, p_drop=p_drop)
        
        # Step 4: Output generation
        self.fc_out = nn.Linear(mamba_d_model, self.out_per_gate)

        # Initialize weights properly
        nn.init.xavier_uniform_(self.fc_in.weight);  nn.init.zeros_(self.fc_in.bias)
        nn.init.xavier_uniform_(self.fc_out.weight); nn.init.zeros_(self.fc_out.bias)

        self._printed_once = False

    def _maybe_log(self, msg: str) -> None:
        if DEBUG_EVERY_FORWARD or not self._printed_once:
            logger.info(msg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with custom Mamba mixer
        
        Args:
            x: [B, d_state] - flattened unitary matrices
        Returns:
            output: [B, MAX_GATES*4] - gate parameters
        """
        B = x.size(0)
        self._maybe_log(f"[MODEL] input: {tuple(x.shape)}")

        # Step 1: Normalize input unitary data
        x = self.in_norm(x)
        self._maybe_log(f"[MODEL] after in_norm: {tuple(x.shape)}")

        # Step 2: Project to sequence token space
        x = self.fc_in(x)
        self._maybe_log(f"[MODEL] after fc_in: {tuple(x.shape)} -> expect [B, {self.num_gates*self.d_model}]")

        # Step 3: Reshape to sequence format for Mamba processing
        x = x.view(B, self.num_gates, self.d_model)
        self._maybe_log(f"[MODEL] as seq: {tuple(x.shape)} (L={self.num_gates}, D={self.d_model})")

        # Step 4: Custom Mamba selective mixing
        x = self.mamba(x)
        self._maybe_log(f"[MODEL] after Custom Mamba ({self.mamba_layers} layers): {tuple(x.shape)}")

        # Step 5: Post-Mamba stabilization
        x = self.post_mb_norm(x)
        self._maybe_log(f"[MODEL] after post_mb_norm: {tuple(x.shape)}")

        # Step 6: Non-linear processing (MLP)
        x = self.block(x)
        self._maybe_log(f"[MODEL] after ResidualFFN: {tuple(x.shape)}")

        # Step 7: Generate gate parameters
        raw = self.fc_out(x)  # [B, L, 4]
        self._maybe_log(f"[MODEL] after fc_out: {tuple(raw.shape)}")

        # Step 8: Apply output constraints
        # Keep angle in [-1, 1]; the rest are raw real values
        angle = torch.tanh(raw[..., 2])
        gate_type = raw[..., 0]
        qubit     = raw[..., 1]
        target    = raw[..., 3]

        out = torch.stack([gate_type, qubit, angle, target], dim=-1)  # [B, L, 4]
        self._maybe_log(f"[MODEL] stacked: {tuple(out.shape)}")

        # Step 9: Flatten for compatibility with training pipeline
        out = out.reshape(B, self.num_gates * 4)
        self._maybe_log(f"[MODEL] final: {tuple(out.shape)}; L={out.size(1)//4}")

        self._printed_once = True
        return out

    def get_model_info(self) -> dict:
        """Return information about the model architecture"""
        total_params = sum(p.numel() for p in self.parameters())
        mamba_params = sum(p.numel() for p in self.mamba.parameters())
        mlp_params = sum(p.numel() for p in self.block.parameters())
        
        return {
            "total_parameters": total_params,
            "mamba_parameters": mamba_params,
            "mlp_parameters": mlp_params,
            "mamba_layers": self.mamba_layers,
            "d_model": self.d_model,
            "architecture": "Custom Mamba Mixer",
            "complexity": "O(n) linear scaling",
            "mixer_type": "Selective State Space Model"
        }


# ------------------------ LR Scheduler ------------------------ #
class WarmupCosine:
    """
    Linear warmup for 'warmup_epochs', then cosine decay to ~0 by 'total_epochs'.
    Call .step(epoch) once per epoch BEFORE your training loop for that epoch.
    """
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int, 
                 total_epochs: int, base_lr: float) -> None:
        self.opt = optimizer
        self.warm = max(1, int(warmup_epochs))
        self.total = max(self.warm + 1, int(total_epochs))
        self.base = float(base_lr)

    def step(self, epoch: int) -> None:
        if epoch < self.warm:
            lr = self.base * float(epoch + 1) / float(self.warm)
        else:
            t = (epoch - self.warm) / max(1, (self.total - self.warm))
            lr = 0.5 * self.base * (1.0 + math.cos(math.pi * t))
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        logger.debug(f"[LR] epoch={epoch} lr={lr:.6e}")


# ------------------------ Factory Functions ------------------------ #
def create_quantum_circuit_model(d_state: int, train_gates: int = None, **kwargs) -> QuantumCircuitModel:
    """
    Factory function to create quantum circuit model with sensible defaults
    """
    if train_gates is None:
        train_gates = MAX_GATES
        
    default_kwargs = {
        'mamba_d_model': 1024,
        'mamba_d_state': 128, 
        'mamba_layers': 2,
        'd_conv': 4,
        'expand': 2,
        'p_drop': 0.3
    }
    default_kwargs.update(kwargs)
    
    model = QuantumCircuitModel(
        d_state=d_state,
        train_gates=train_gates,
        **default_kwargs
    )
    
    # Log model information
    info = model.get_model_info()
    logger.info(f"[MODEL] Created Custom Mamba Model:")
    logger.info(f"[MODEL]   Architecture: {info['architecture']}")
    logger.info(f"[MODEL]   Total parameters: {info['total_parameters']:,}")
    logger.info(f"[MODEL]   Mamba parameters: {info['mamba_parameters']:,} ({100*info['mamba_parameters']/info['total_parameters']:.1f}%)")
    logger.info(f"[MODEL]   MLP parameters: {info['mlp_parameters']:,} ({100*info['mlp_parameters']/info['total_parameters']:.1f}%)")
    logger.info(f"[MODEL]   Layers: {info['mamba_layers']}")
    logger.info(f"[MODEL]   Complexity: {info['complexity']}")
    
    return model


__all__ = [
    "CustomMambaBlock",
    "CustomMamba", 
    "ResidualFFN",
    "QuantumCircuitModel",
    "WarmupCosine",
    "create_quantum_circuit_model",
    "GradScaler",
    "autocast", 
    "AMP_DTYPE",
    "MAX_GATES",
]
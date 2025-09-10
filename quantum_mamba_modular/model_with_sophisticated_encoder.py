import torch
import torch.nn as nn
import math
import json
import os
import copy
from functools import partial
from dataclasses import dataclass

from mamba_ssm.modules.mamba_simple import Mamba
from mamba_ssm.modules.mamba2 import Mamba2
from mamba_ssm.modules.mha import MHA
from mamba_ssm.modules.mlp import GatedMLP
from mamba_ssm.modules.block import Block

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

from config import QuantumMambaConfig


@dataclass
class UnitaryEncoderConfig:
    cond_emb_size: int
    model_features: list[int] 
    num_heads: int
    transformer_depths: list[int]
    dropout: float


class PositionalEncoding2D(nn.Module):
    """2D positional encoding for spatial data."""
    
    def __init__(self, d_model, dropout=0.0, max_len=5000, freq_factor=10000.0):
        super().__init__()
        self.d_model_half = d_model // 2
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encoding
        pe = torch.zeros(max_len, self.d_model_half)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        
        div_term = torch.exp(torch.arange(0, self.d_model_half, 2).float() *
                           -(math.log(freq_factor) / self.d_model_half))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Arguments:
            x: Tensor, shape [batch_size, channels, height, width]
        """
        # Spatial (height) encoding
        p1 = self.pe[:x.size(2), :].permute(1, 0).unsqueeze(0).unsqueeze(-1)  # [1, d_model_half, height, 1]
        # Temporal (width) encoding  
        p2 = self.pe[:x.size(3), :].permute(1, 0).unsqueeze(0).unsqueeze(-2)  # [1, d_model_half, 1, width]
        
        # Apply encodings to respective halves of channels
        x[:, :self.d_model_half] = x[:, :self.d_model_half] + p1
        x[:, self.d_model_half:] = x[:, self.d_model_half:] + p2
        
        return self.dropout(x)


class DownBlock2D(nn.Module):
    """Downsampling block with convolution."""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm = nn.GroupNorm(8, out_channels)
        self.act = nn.SiLU()
        
    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class SpatialTransformerSelfAttn(nn.Module):
    """Spatial transformer with self-attention."""
    
    def __init__(self, channels, num_heads=8, depth=4, dropout=0.1):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm = nn.GroupNorm(8, channels)
        
        # Multi-layer transformer
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=channels,
                nhead=num_heads,
                dim_feedforward=channels * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True
            ) for _ in range(depth)
        ])
        
    def forward(self, x):
        # x: [batch, channels, height, width]
        b, c, h, w = x.shape
        
        # Normalize
        x_norm = self.norm(x)
        
        # Reshape for attention
        x_flat = x_norm.view(b, c, h * w).transpose(1, 2)  # [b, h*w, c]
        
        # Apply transformer layers
        for layer in self.layers:
            x_flat = layer(x_flat)
            
        # Reshape back
        x_out = x_flat.transpose(1, 2).view(b, c, h, w)
        
        # Residual connection
        return x + x_out


class SophisticatedUnitaryEncoder(nn.Module):
    """Advanced encoder for unitary matrices with spatial awareness and attention."""
    
    def __init__(self, cond_emb_size, model_features=None, num_heads=8, transformer_depths=[4, 4], dropout=0.1):
        super().__init__()
        
        self.cond_emb_size = cond_emb_size
        
        if model_features is None:
            in_ch = 2  # complex split into real and imaginary
            mid_ch1 = cond_emb_size // 4
            mid_ch2 = cond_emb_size // 2
            out_ch = cond_emb_size
            model_features = [in_ch, mid_ch1, mid_ch2, out_ch]
        else:
            assert len(model_features) == 4
            
        in_ch, mid_ch1, mid_ch2, out_ch = model_features
        
        self.config = UnitaryEncoderConfig(cond_emb_size, model_features, num_heads, transformer_depths, dropout)
        
        # Initial convolution
        self.conv_in = nn.Conv2d(in_ch, mid_ch1, kernel_size=1, stride=1, padding=0)
        self.pos_enc = PositionalEncoding2D(d_model=mid_ch1)
        
        # Downsampling
        self.down1 = DownBlock2D(mid_ch1, mid_ch2, kernel_size=2, stride=2, padding=0)
        
        # Spatial transformers
        assert len(transformer_depths) == 2
        self.spatial_transformer1 = SpatialTransformerSelfAttn(
            mid_ch1, num_heads=num_heads, depth=transformer_depths[0], dropout=dropout
        )
        self.spatial_transformer2 = SpatialTransformerSelfAttn(
            mid_ch2, num_heads=num_heads, depth=transformer_depths[1], dropout=dropout
        )
        
        # Output head
        self.head = nn.Conv2d(mid_ch2, out_ch, kernel_size=1, stride=1, padding=0)
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights with zeros for the head to start conservatively."""
        self.head.weight.data.zero_()
        if self.head.bias is not None:
            self.head.bias.data.zero_()
            
    def forward(self, x):
        """
        Forward pass through the sophisticated encoder.
        
        Args:
            x: [batch, 2, 2^n, 2^n] where n=num_qubits
            
        Returns:
            [batch, seq_len, d_model] encoded representation
        """
        b = x.shape[0]
        
        # Initial convolution and positional encoding
        x = self.conv_in(x)
        x = self.pos_enc(x)
        
        # First spatial transformer
        x = self.spatial_transformer1(x)
        
        # Downsample
        x = self.down1(x)
        
        # Second spatial transformer
        x = self.spatial_transformer2(x)
        
        # Output head
        x = self.head(x)
        
        # Reshape to sequence format: [batch, channels, height, width] -> [batch, seq_len, channels]
        x = x.view(b, self.cond_emb_size, -1).transpose(1, 2)
        
        return x


def create_block(
    d_model,
    d_intermediate,
    ssm_cfg=None,
    attn_layer_idx=None,
    attn_cfg=None,
    norm_epsilon=1e-5,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    device=None,
    dtype=None,
):
    """Create a Mamba/Attention block."""
    if ssm_cfg is None:
        ssm_cfg = {}
    if attn_layer_idx is None:
        attn_layer_idx = []
    if attn_cfg is None:
        attn_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    
    if layer_idx not in attn_layer_idx:
        ssm_cfg = copy.deepcopy(ssm_cfg) if ssm_cfg is not None else {}
        ssm_layer = ssm_cfg.pop("layer", "Mamba1")
        if ssm_layer not in ["Mamba1", "Mamba2"]:
            raise ValueError(f"Invalid ssm_layer: {ssm_layer}, only support Mamba1 and Mamba2")
        mixer_cls = partial(
            Mamba2 if ssm_layer == "Mamba2" else Mamba,
            layer_idx=layer_idx,
            **ssm_cfg,
            **factory_kwargs
        )
    else:
        mixer_cls = partial(MHA, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)
    
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    
    if d_intermediate == 0:
        mlp_cls = nn.Identity
    else:
        mlp_cls = partial(
            GatedMLP, hidden_features=d_intermediate, out_features=d_model, **factory_kwargs
        )
    
    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,
):
    """Initialize model weights following Mamba conventions."""
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


class QuantumMixerModel(nn.Module):
    """Core Mamba-based mixer model for quantum circuit synthesis."""
    
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        d_intermediate: int,
        ssm_cfg=None,
        attn_layer_idx=None,
        attn_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = False,
        initializer_cfg=None,
        fused_add_norm=False,
        residual_in_fp32=False,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32

        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model,
                    d_intermediate=d_intermediate,
                    ssm_cfg=ssm_cfg,
                    attn_layer_idx=attn_layer_idx,
                    attn_cfg=attn_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )

        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model, eps=norm_epsilon, **factory_kwargs
        )

        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
                n_residuals_per_layer=1 if d_intermediate == 0 else 2,
            )
        )

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        """Allocate KV cache for inference."""
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    def forward(self, hidden_states, inference_params=None, **mixer_kwargs):
        """Forward pass through mixer layers."""
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                hidden_states, residual, inference_params=inference_params, **mixer_kwargs
            )
        
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            hidden_states = layer_norm_fn(
                hidden_states,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
                is_rms_norm=isinstance(self.norm_f, RMSNorm),
            )
        return hidden_states


class QuantumCircuitModel(nn.Module):
    """Main model for quantum circuit synthesis from unitary matrices."""
    
    def __init__(
        self,
        config: QuantumMambaConfig,
        initializer_cfg=None,
        device=None,
        dtype=None,
    ):
        self.config = config
        factory_kwargs = {"device": device, "dtype": dtype}
        
        super().__init__()
        
        self.num_qubits = config.num_qubits
        self.max_gates = config.max_gates
        self.num_gate_types = config.num_gate_types
        self.d_model = config.d_model
        
        # 1) Sophisticated Encoder: unitary matrix to d_model with spatial awareness
        encoder_config = getattr(config, 'encoder_config', {})
        self.unitary_encoder = SophisticatedUnitaryEncoder(
            cond_emb_size=config.d_model,
            num_heads=encoder_config.get('num_heads', 8),
            transformer_depths=encoder_config.get('transformer_depths', [4, 4]),
            dropout=encoder_config.get('dropout', 0.1),
        )
        
        # 2) Learned step embeddings (like positional encodings)
        self.step_embeddings = nn.Parameter(
            torch.randn(config.max_gates, config.d_model) * 0.02
        )
        
        # 3) Main Mamba backbone
        self.backbone = QuantumMixerModel(
            d_model=config.d_model,
            n_layer=config.n_layer,
            d_intermediate=config.d_intermediate,
            ssm_cfg=config.ssm_cfg,
            attn_layer_idx=config.attn_layer_idx,
            attn_cfg=config.attn_cfg,
            norm_epsilon=config.norm_epsilon,
            rms_norm=config.rms_norm,
            initializer_cfg=initializer_cfg,
            fused_add_norm=config.fused_add_norm,
            residual_in_fp32=config.residual_in_fp32,
            **factory_kwargs,
        )
        
        # 4) Split output heads for different gate parameters
        Q = self.num_qubits
        G = self.num_gate_types
        
        self.gate_type_head = nn.Linear(config.d_model, G, bias=False, **factory_kwargs)
        self.control_qubit_head = nn.Linear(config.d_model, Q, bias=False, **factory_kwargs)  
        self.target_qubit_head = nn.Linear(config.d_model, Q, bias=False, **factory_kwargs)
        self.angle_head = nn.Linear(config.d_model, 2, bias=True, **factory_kwargs)  # sin, cos
        self.eos_head = nn.Linear(config.d_model, 1, bias=True, **factory_kwargs)  # end of sequence
        self.eos_position_head = nn.Linear(config.d_model, config.max_gates, bias=True, **factory_kwargs)

        self.dropout = nn.Dropout(p=0.1)

        # Initialize weights - cover all components including heads and encoder
        self.apply(
            partial(
                _init_weights,
                n_layer=config.n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
                n_residuals_per_layer=1 if config.d_intermediate == 0 else 2,
            )
        )
    
    def _tie_weights(self):
        """Tie input and output embeddings if needed."""
        pass
    
    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        """Allocate inference cache for the backbone."""
        return self.backbone.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

    def forward(self, unitary_matrix, seqlen=None, inference_params=None, **mixer_kwargs):
        """
        Forward pass: unitary matrix -> circuit parameters with variable sequence length.
        
        Args:
            unitary_matrix: [batch_size, 2*(2^num_qubits)^2] flattened complex unitary
            seqlen: Optional sequence length (default: max_gates)
            inference_params: Optional inference parameters for Mamba layers
            **mixer_kwargs: Additional arguments for mixer layers
            
        Returns:
            Dict with split heads: gate_type_logits, control_qubit_logits, etc.
        """
        T = seqlen or self.max_gates
        batch_size = unitary_matrix.shape[0]
        
        # 1) Reshape unitary matrix from flattened to 2D complex format
        # Input: [B, 2*(2^n)^2] -> [B, 2, 2^n, 2^n] where n=num_qubits
        matrix_dim = int(math.sqrt(unitary_matrix.shape[1] // 2))  # 2^num_qubits
        unitary_2d = unitary_matrix.view(batch_size, 2, matrix_dim, matrix_dim)
        
        # 2) Encode with sophisticated encoder
        encoded_seq = self.unitary_encoder(unitary_2d)  # [B, seq_len, d_model]
        
        # 3) Pool the encoded sequence to get a single representation
        z = encoded_seq.mean(dim=1)  # [B, d_model] - average pooling over spatial sequence
        z = self.dropout(z)
        
        # 4) Add step embeddings to create sequence for circuit generation
        x = z.unsqueeze(1) + self.step_embeddings[:T].unsqueeze(0)  # [B, T, d_model]
        
        # 5) Process through Mamba backbone
        h = self.backbone(x, inference_params=inference_params, **mixer_kwargs)  # [B, T, d_model]
        h = self.dropout(h)
        
        
        # Categorical EOS
        pooled = h.mean(dim=1)                   # [B, d_model]
        eos_position_logits = self.eos_position_head(pooled)  # [B, T]

        # 6) Generate parameters through split heads
        return {
            "gate_type_logits": self.gate_type_head(h),       # [B, T, G]
            "control_qubit_logits": self.control_qubit_head(h), # [B, T, Q]
            "target_qubit_logits": self.target_qubit_head(h),   # [B, T, Q] 
            "angle_sin_cos": torch.tanh(self.angle_head(h)),    # [B, T, 2] in [-1,1]
            "eos_position_logits": eos_position_logits #self.eos_head(h),                     # [B, T, 1]
        }

    @classmethod
    def from_config(cls, config: QuantumMambaConfig, device=None, dtype=None, **kwargs):
        """Create model from configuration."""
        return cls(config, device=device, dtype=dtype, **kwargs)

    def save_pretrained(self, save_directory):
        """Save model and configuration to directory."""
        os.makedirs(save_directory, exist_ok=True)
        
        # Save model state dict
        model_path = os.path.join(save_directory, 'pytorch_model.bin')
        torch.save(self.state_dict(), model_path)
        
        # Save config
        config_path = os.path.join(save_directory, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config.__dict__, f, indent=4)
# # # =========================================================
# # # MixerModel Integration for Quantum Circuit Project
# # # =========================================================

# # def create_block(
# #     d_model,
# #     d_intermediate,
# #     ssm_cfg=None,
# #     attn_layer_idx=None,
# #     attn_cfg=None,
# #     norm_epsilon=1e-5,
# #     rms_norm=False,
# #     residual_in_fp32=False,
# #     fused_add_norm=False,
# #     layer_idx=None,
# #     device=None,
# #     dtype=None,
# # ):
# #     """Create a mixer block (Mamba, Mamba2, or MHA)"""
# #     if ssm_cfg is None:
# #         ssm_cfg = {}
# #     if attn_layer_idx is None:
# #         attn_layer_idx = []
# #     if attn_cfg is None:
# #         attn_cfg = {}
# #     factory_kwargs = {"device": device, "dtype": dtype}
    
# #     if layer_idx not in attn_layer_idx:
# #         # Create SSM layer (Mamba1 or Mamba2)
# #         ssm_cfg = copy.deepcopy(ssm_cfg) if ssm_cfg is not None else {}
# #         ssm_layer = ssm_cfg.pop("layer", "Mamba1")
# #         if ssm_layer not in ["Mamba1", "Mamba2"]:
# #             raise ValueError(f"Invalid ssm_layer: {ssm_layer}, only support Mamba1 and Mamba2")
# #         mixer_cls = partial(
# #             Mamba2 if ssm_layer == "Mamba2" else Mamba,
# #             layer_idx=layer_idx,
# #             **ssm_cfg,
# #             **factory_kwargs
# #         )
# #     else:
# #         # Create attention layer
# #         mixer_cls = partial(MHA, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)
    
# #     # Normalization layer
# #     norm_cls = partial(
# #         nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
# #     )
    
# #     # MLP layer
# #     if d_intermediate == 0:
# #         mlp_cls = nn.Identity
# #     else:
# #         mlp_cls = partial(
# #             GatedMLP, hidden_features=d_intermediate, out_features=d_model, **factory_kwargs
# #         )
    
# #     block = Block(
# #         d_model,
# #         mixer_cls,
# #         mlp_cls,
# #         norm_cls=norm_cls,
# #         fused_add_norm=fused_add_norm,
# #         residual_in_fp32=residual_in_fp32,
# #     )
# #     block.layer_idx = layer_idx
# #     return block


# # def _init_weights(
# #     module,
# #     n_layer,
# #     initializer_range=0.02,  # Now only used for embedding layer.
# #     rescale_prenorm_residual=True,
# #     n_residuals_per_layer=1,  # Change to 2 if we have MLP
# # ):
# #     """Weight initialization following GPT-2/Mamba conventions"""
# #     if isinstance(module, nn.Linear):
# #         if module.bias is not None:
# #             if not getattr(module.bias, "_no_reinit", False):
# #                 nn.init.zeros_(module.bias)
# #     elif isinstance(module, nn.Embedding):
# #         nn.init.normal_(module.weight, std=initializer_range)

# #     if rescale_prenorm_residual:
# #         for name, p in module.named_parameters():
# #             if name in ["out_proj.weight", "fc2.weight"]:
# #                 nn.init.kaiming_uniform_(p, a=math.sqrt(5))
# #                 with torch.no_grad():
# #                     p /= math.sqrt(n_residuals_per_layer * n_layer)


# # class MixerModel(nn.Module):
# #     """
# #     Integrated MixerModel supporting Mamba1, Mamba2, and MHA layers
# #     This replaces the basic Mamba implementation with a more robust version
# #     """
# #     def __init__(
# #         self,
# #         d_model: int,
# #         n_layer: int,
# #         d_intermediate: int,
# #         vocab_size: int = None,  # Made optional for non-language tasks
# #         ssm_cfg=None,
# #         attn_layer_idx=None,
# #         attn_cfg=None,
# #         norm_epsilon: float = 1e-5,
# #         rms_norm: bool = False,
# #         initializer_cfg=None,
# #         fused_add_norm=False,
# #         residual_in_fp32=False,
# #         device=None,
# #         dtype=None,
# #         include_embedding=False,  # Set to False for quantum circuits
# #     ) -> None:
# #         factory_kwargs = {"device": device, "dtype": dtype}
# #         super().__init__()
# #         self.residual_in_fp32 = residual_in_fp32
# #         self.include_embedding = include_embedding

# #         # Optional embedding layer (not needed for quantum circuits)
# #         if include_embedding and vocab_size is not None:
# #             self.embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)
# #         else:
# #             self.embedding = None

# #         # Fused add norm setup
# #         self.fused_add_norm = fused_add_norm
# #         if self.fused_add_norm:
# #             if layer_norm_fn is None or rms_norm_fn is None:
# #                 raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

# #         # Create mixer layers
# #         self.layers = nn.ModuleList([
# #             create_block(
# #                 d_model,
# #                 d_intermediate=d_intermediate,
# #                 ssm_cfg=ssm_cfg,
# #                 attn_layer_idx=attn_layer_idx,
# #                 attn_cfg=attn_cfg,
# #                 norm_epsilon=norm_epsilon,
# #                 rms_norm=rms_norm,
# #                 residual_in_fp32=residual_in_fp32,
# #                 fused_add_norm=fused_add_norm,
# #                 layer_idx=i,
# #                 **factory_kwargs,
# #             )
# #             for i in range(n_layer)
# #         ])

# #         # Final normalization
# #         self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
# #             d_model, eps=norm_epsilon, **factory_kwargs
# #         )

# #         # Initialize weights if specified
# #         if initializer_cfg is not None:
# #             self.apply(partial(_init_weights, n_layer=n_layer, **initializer_cfg))

# #     def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
# #         """Allocate inference cache for efficient generation"""
# #         return {
# #             i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
# #             for i, layer in enumerate(self.layers)
# #         }

# #     def forward(self, input_ids=None, hidden_states=None, inference_params=None, **mixer_kwargs):
# #         """
# #         Forward pass through the mixer model
        
# #         Args:
# #             input_ids: Token IDs (for language tasks with embedding)
# #             hidden_states: Direct hidden states input (for non-language tasks like quantum circuits)
# #             inference_params: Parameters for efficient inference
# #         """
# #         if hidden_states is not None:
# #             # Direct hidden states input (quantum circuit case)
# #             x = hidden_states
# #         elif input_ids is not None and self.embedding is not None:
# #             # Token-based input (language tasks)
# #             x = self.embedding(input_ids)
# #         else:
# #             raise ValueError("Either input_ids (with embedding) or hidden_states must be provided")

# #         residual = None
        
# #         # Pass through all mixer layers
# #         for layer in self.layers:
# #             x, residual = layer(x, residual, inference_params=inference_params, **mixer_kwargs)
        
# #         # Final normalization
# #         if not self.fused_add_norm:
# #             residual = (x + residual) if residual is not None else x
# #             x = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
# #         else:
# #             x = layer_norm_fn(
# #                 x,
# #                 self.norm_f.weight,
# #                 self.norm_f.bias,
# #                 eps=self.norm_f.eps,
# #                 residual=residual,
# #                 prenorm=False,
# #                 residual_in_fp32=self.residual_in_fp32,
# #                 is_rms_norm=isinstance(self.norm_f, RMSNorm)
# #             )
        
# #         return x


# # class ResidualFFN(nn.Module):
# #     """LayerNorm -> GELU MLP -> residual add"""
# #     def __init__(self, d_model, mult=4, p_drop=0.3):
# #         super().__init__()
# #         self.norm = nn.LayerNorm(d_model)
# #         self.ffn  = nn.Sequential(
# #             nn.Linear(d_model, d_model*mult),
# #             nn.GELU(),
# #             nn.Dropout(p_drop),
# #             nn.Linear(d_model*mult, d_model),
# #             nn.Dropout(p_drop),
# #         )
# #     def forward(self, x):
# #         return x + self.ffn(self.norm(x))


# # class QuantumCircuitModel(nn.Module):
# #     """
# #     Enhanced Quantum Circuit Model using MixerModel
    
# #     Improvements over the original:
# #     - Uses production-ready MixerModel instead of basic Mamba
# #     - Supports both Mamba1 and Mamba2 architectures
# #     - Configurable attention layers for hybrid models
# #     - Better weight initialization and normalization options
# #     - Inference caching support for generation
# #     """
# #     def __init__(self, 
# #                  d_state, 
# #                  train_gates,
# #                  mamba_d_model=1024, 
# #                  mamba_d_state=128,
# #                  mamba_layers=2,
# #                  d_conv=4, 
# #                  expand=2, 
# #                  p_drop=0.1,
# #                  # New MixerModel parameters
# #                  ssm_layer="Mamba1",      # "Mamba1" or "Mamba2"
# #                  d_intermediate=None,     # MLP hidden dim, if None uses mamba_d_model * 4
# #                  attn_layer_idx=None,     # List of layer indices to use attention instead of SSM
# #                  rms_norm=False,          # Use RMSNorm instead of LayerNorm
# #                  fused_add_norm=False,    # Use fused operations for speed
# #                  residual_in_fp32=False,  # Compute residuals in fp32 for stability
# #                  ):
# #         super().__init__()
# #         self.num_gates = train_gates
# #         self.out_per_gate = 4
# #         self.d_model = mamba_d_model
# #         self.mamba_layers = mamba_layers
# #         self.ssm_layer = ssm_layer

# #         # Set default intermediate dimension for MLP layers
# #         if d_intermediate is None:
# #             d_intermediate = mamba_d_model * 4

# #         # Input processing
# #         self.in_norm = nn.LayerNorm(d_state)
# #         self.fc_in   = nn.Linear(d_state, self.num_gates * mamba_d_model)

# #         # Configure MixerModel
# #         ssm_cfg = {
# #             "layer": ssm_layer,
# #             "d_state": mamba_d_state,
# #             "d_conv": d_conv,
# #             "expand": expand,
# #         }
        
# #         attn_cfg = {
# #             "num_heads": max(1, mamba_d_model // 64),  # Reasonable default
# #             "qkv_proj_bias": False,
# #             "out_proj_bias": False,
# #         }

# #         # Create the MixerModel (this replaces the basic Mamba)
# #         self.mixer = MixerModel(
# #             d_model=mamba_d_model,
# #             n_layer=mamba_layers,
# #             d_intermediate=d_intermediate,
# #             vocab_size=None,  # No embedding needed for quantum circuits
# #             ssm_cfg=ssm_cfg,
# #             attn_layer_idx=attn_layer_idx or [],
# #             attn_cfg=attn_cfg,
# #             rms_norm=rms_norm,
# #             fused_add_norm=fused_add_norm,
# #             residual_in_fp32=residual_in_fp32,
# #             include_embedding=False,  # We handle input projection ourselves
# #         )

# #         # Post-processing
# #         self.post_mb_norm = nn.LayerNorm(mamba_d_model)
# #         self.block = ResidualFFN(mamba_d_model, mult=2, p_drop=p_drop)  # Reduced from mult=4 to mult=2

# #         # Output generation
# #         self.fc_out = nn.Linear(mamba_d_model, self.out_per_gate)

# #         # Initialize weights
# #         nn.init.xavier_uniform_(self.fc_in.weight)
# #         nn.init.zeros_(self.fc_in.bias)
# #         nn.init.xavier_uniform_(self.fc_out.weight)
# #         nn.init.zeros_(self.fc_out.bias)

# #         # Debug toggle
# #         self._printed_once = False

# #     def maybe_print(self, msg):
# #         if DEBUG_EVERY_FORWARD or not self._printed_once:
# #             logger.debug(msg)

# #     def forward(self, x):  # x: [B, d_state]
# #         B = x.size(0)
# #         self.maybe_print(f"[MODEL] input: {tuple(x.shape)}")

# #         # Step 1: Normalize input unitary data
# #         x = self.in_norm(x)
# #         self.maybe_print(f"[MODEL] after in_norm: {tuple(x.shape)}")

# #         # Step 2: Project to sequence token space
# #         x = self.fc_in(x)
# #         self.maybe_print(f"[MODEL] after fc_in: {tuple(x.shape)}  (expect [B, {self.num_gates*self.d_model}])")

# #         # Step 3: Reshape to sequence format
# #         x = x.view(B, self.num_gates, self.d_model)
# #         self.maybe_print(f"[MODEL] after view -> seq: {tuple(x.shape)}  (L={self.num_gates}, D={self.d_model})")

# #         # Step 4: MixerModel processing (enhanced version of Mamba)
# #         x = self.mixer(hidden_states=x)
# #         self.maybe_print(f"[MODEL] after MixerModel ({self.ssm_layer}, {self.mamba_layers} layers): {tuple(x.shape)}")

# #         # Step 5: Post-mixer normalization and MLP
# #         x = self.post_mb_norm(x)
# #         self.maybe_print(f"[MODEL] after post_mb_norm: {tuple(x.shape)}")

# #         x = self.block(x)
# #         self.maybe_print(f"[MODEL] after ResidualFFN: {tuple(x.shape)}")

# #         # Step 6: Generate gate parameters
# #         raw = self.fc_out(x)  # [B,L,4]
# #         self.maybe_print(f"[MODEL] after fc_out (raw): {tuple(raw.shape)}")

# #         # Step 7: Apply output constraints
# #         angle = torch.tanh(raw[..., 2])  # Keep angles in [-1, 1]
# #         gate_type = raw[..., 0]
# #         qubit     = raw[..., 1]
# #         target    = raw[..., 3]
# #         out = torch.stack([gate_type, qubit, angle, target], dim=-1)
# #         self.maybe_print(f"[MODEL] stacked out: {tuple(out.shape)}")

# #         # Step 8: Flatten for compatibility with existing training pipeline
# #         out = out.reshape(B, self.num_gates * 4)
# #         self.maybe_print(f"[MODEL] final flat: {tuple(out.shape)} ; fourL={out.size(1)} L={out.size(1)//4}")

# #         self._printed_once = True
# #         return out

# #     def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
# #         """Allocate inference cache for efficient generation"""
# #         return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

# #     def get_model_info(self) -> dict:
# #         """Return information about the model architecture"""
# #         total_params = sum(p.numel() for p in self.parameters())
# #         mixer_params = sum(p.numel() for p in self.mixer.parameters())
# #         mlp_params = sum(p.numel() for p in self.block.parameters())
        
# #         return {
# #             "total_parameters": total_params,
# #             "mixer_parameters": mixer_params, 
# #             "mlp_parameters": mlp_params,
# #             "mamba_layers": self.mamba_layers,
# #             "d_model": self.d_model,
# #             "architecture": f"MixerModel ({self.ssm_layer})",
# #             "ssm_layer": self.ssm_layer,
# #             "complexity": "O(n) linear scaling"
# #         }


# # # =========================================================
# # # Factory function for easy model creation
# # # =========================================================
# # def create_enhanced_quantum_model(d_state: int, train_gates: int, **kwargs) -> QuantumCircuitModel:
# #     """
# #     Factory function to create quantum circuit model with enhanced defaults
    
# #     Usage examples:
    
# #     # Basic usage (same as original)
# #     model = create_enhanced_quantum_model(d_state=1024, train_gates=30)
    
# #     # Use Mamba2 with more layers
# #     model = create_enhanced_quantum_model(
# #         d_state=1024, train_gates=30,
# #         ssm_layer="Mamba2", mamba_layers=4
# #     )
    
# #     # Hybrid model with attention layers
# #     model = create_enhanced_quantum_model(
# #         d_state=1024, train_gates=30,
# #         mamba_layers=6, attn_layer_idx=[2, 4]
# #     )
# #     """
# #     default_kwargs = {
# #         'mamba_d_model': 1024,
# #         'mamba_d_state': 128,
# #         'mamba_layers': 2,
# #         'd_conv': 4,
# #         'expand': 2,
# #         'p_drop': 0.1,
# #         'ssm_layer': 'Mamba1',        # Can be 'Mamba1' or 'Mamba2'
# #         'd_intermediate': None,       # Will default to mamba_d_model * 4  
# #         'attn_layer_idx': None,       # No attention layers by default
# #         'rms_norm': False,            # Use LayerNorm by default
# #         'fused_add_norm': False,      # Disable fused ops by default
# #         'residual_in_fp32': False,    # Standard precision by default
# #     }
# #     default_kwargs.update(kwargs)
    
# #     model = QuantumCircuitModel(
# #         d_state=d_state,
# #         train_gates=train_gates,
# #         **default_kwargs
# #     )
    
# #     # Log model information
# #     info = model.get_model_info()
# #     logger.debug(f"[MODEL] Created Enhanced Quantum Circuit Model:")
# #     logger.debug(f"[MODEL]   Architecture: {info['architecture']}")
# #     logger.debug(f"[MODEL]   Total parameters: {info['total_parameters']:,}")
# #     logger.debug(f"[MODEL]   Mixer parameters: {info['mixer_parameters']:,} ({100*info['mixer_parameters']/info['total_parameters']:.1f}%)")
# #     logger.debug(f"[MODEL]   MLP parameters: {info['mlp_parameters']:,} ({100*info['mlp_parameters']/info['total_parameters']:.1f}%)")
# #     logger.debug(f"[MODEL]   Layers: {info['mamba_layers']}")
# #     logger.debug(f"[MODEL]   SSM Layer: {info['ssm_layer']}")
    
# #     return model


# #mixer with all func:
# # model.py
# """
# Models and Schedulers with MixerModel Integration
# ------------------------------------------------
# - ResidualFFN: small pre-norm residual MLP used after the sequence block
# - QuantumCircuitModel: MixerModel-based sequence regressor over gate rows
# - WarmupCosine: linear warmup + cosine decay LR schedule

# Env flags
# ---------
# - DEBUG_EVERY_FORWARD=1  -> log model tensor shapes on first forward (or every forward)
# - AMP_DTYPE: exported here for train scripts (set to None to fully disable AMP)
# """

# from __future__ import annotations

# import os
# import math
# import logging
# import copy
# from functools import partial

# import torch
# import torch.nn as nn

# # Import MixerModel components
# try:
#     from mamba_ssm.modules.mamba_simple import Mamba
#     from mamba_ssm.modules.mamba2 import Mamba2
#     from mamba_ssm.modules.mha import MHA
#     from mamba_ssm.modules.mlp import GatedMLP
#     from mamba_ssm.modules.block import Block
# except ImportError as e:
#     raise ImportError("Install mamba-ssm: pip install mamba-ssm") from e

# try:
#     from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
# except ImportError:
#     RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

# from qutils import MAX_GATES

# # Mixed precision knobs (importable by train.py)
# from torch.amp import GradScaler, autocast  # re-exported for convenience  # noqa: F401
# AMP_DTYPE = torch.float16  # set to None in train.py to disable mixed precision

# # Debug toggle
# DEBUG_EVERY_FORWARD: bool = bool(int(os.getenv("DEBUG_EVERY_FORWARD", "0")))

# logger = logging.getLogger(__name__)
# if not logger.handlers:
#     _h = logging.StreamHandler()
#     _h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
#     logger.addHandler(_h)
# logger.setLevel(logging.INFO)


# # ------------------------ MixerModel Components ------------------------ #

# def create_block(
#     d_model,
#     d_intermediate,
#     ssm_cfg=None,
#     attn_layer_idx=None,
#     attn_cfg=None,
#     norm_epsilon=1e-5,
#     rms_norm=False,
#     residual_in_fp32=False,
#     fused_add_norm=False,
#     layer_idx=None,
#     device=None,
#     dtype=None,
# ):
#     """Create a mixer block (Mamba, Mamba2, or MHA)"""
#     if ssm_cfg is None:
#         ssm_cfg = {}
#     if attn_layer_idx is None:
#         attn_layer_idx = []
#     if attn_cfg is None:
#         attn_cfg = {}
#     factory_kwargs = {"device": device, "dtype": dtype}
    
#     if layer_idx not in attn_layer_idx:
#         # Create SSM layer (Mamba1 or Mamba2)
#         ssm_cfg = copy.deepcopy(ssm_cfg) if ssm_cfg is not None else {}
#         ssm_layer = ssm_cfg.pop("layer", "Mamba1")
#         if ssm_layer not in ["Mamba1", "Mamba2"]:
#             raise ValueError(f"Invalid ssm_layer: {ssm_layer}, only support Mamba1 and Mamba2")
#         mixer_cls = partial(
#             Mamba2 if ssm_layer == "Mamba2" else Mamba,
#             layer_idx=layer_idx,
#             **ssm_cfg,
#             **factory_kwargs
#         )
#     else:
#         # Create attention layer
#         mixer_cls = partial(MHA, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)
    
#     # Normalization layer
#     norm_cls = partial(
#         nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
#     )
    
#     # MLP layer
#     if d_intermediate == 0:
#         mlp_cls = nn.Identity
#     else:
#         mlp_cls = partial(
#             GatedMLP, hidden_features=d_intermediate, out_features=d_model, **factory_kwargs
#         )
    
#     block = Block(
#         d_model,
#         mixer_cls,
#         mlp_cls,
#         norm_cls=norm_cls,
#         fused_add_norm=fused_add_norm,
#         residual_in_fp32=residual_in_fp32,
#     )
#     block.layer_idx = layer_idx
#     return block


# def _init_weights(
#     module,
#     n_layer,
#     initializer_range=0.02,
#     rescale_prenorm_residual=True,
#     n_residuals_per_layer=1,
# ):
#     """Weight initialization following GPT-2/Mamba conventions"""
#     if isinstance(module, nn.Linear):
#         if module.bias is not None:
#             if not getattr(module.bias, "_no_reinit", False):
#                 nn.init.zeros_(module.bias)
#     elif isinstance(module, nn.Embedding):
#         nn.init.normal_(module.weight, std=initializer_range)

#     if rescale_prenorm_residual:
#         for name, p in module.named_parameters():
#             if name in ["out_proj.weight", "fc2.weight"]:
#                 nn.init.kaiming_uniform_(p, a=math.sqrt(5))
#                 with torch.no_grad():
#                     p /= math.sqrt(n_residuals_per_layer * n_layer)


# class MixerModel(nn.Module):
#     """
#     Integrated MixerModel supporting Mamba1, Mamba2, and MHA layers
#     """
#     def __init__(
#         self,
#         d_model: int,
#         n_layer: int,
#         d_intermediate: int,
#         vocab_size: int = None,
#         ssm_cfg=None,
#         attn_layer_idx=None,
#         attn_cfg=None,
#         norm_epsilon: float = 1e-5,
#         rms_norm: bool = False,
#         initializer_cfg=None,
#         fused_add_norm=False,
#         residual_in_fp32=False,
#         device=None,
#         dtype=None,
#         include_embedding=False,
#     ) -> None:
#         factory_kwargs = {"device": device, "dtype": dtype}
#         super().__init__()
#         self.residual_in_fp32 = residual_in_fp32
#         self.include_embedding = include_embedding

#         # Optional embedding layer (not needed for quantum circuits)
#         if include_embedding and vocab_size is not None:
#             self.embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)
#         else:
#             self.embedding = None

#         # Fused add norm setup
#         self.fused_add_norm = fused_add_norm
#         if self.fused_add_norm:
#             if layer_norm_fn is None or rms_norm_fn is None:
#                 raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

#         # Create mixer layers
#         self.layers = nn.ModuleList([
#             create_block(
#                 d_model,
#                 d_intermediate=d_intermediate,
#                 ssm_cfg=ssm_cfg,
#                 attn_layer_idx=attn_layer_idx,
#                 attn_cfg=attn_cfg,
#                 norm_epsilon=norm_epsilon,
#                 rms_norm=rms_norm,
#                 residual_in_fp32=residual_in_fp32,
#                 fused_add_norm=fused_add_norm,
#                 layer_idx=i,
#                 **factory_kwargs,
#             )
#             for i in range(n_layer)
#         ])

#         # Final normalization
#         self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
#             d_model, eps=norm_epsilon, **factory_kwargs
#         )

#         # Initialize weights if specified
#         if initializer_cfg is not None:
#             self.apply(partial(_init_weights, n_layer=n_layer, **initializer_cfg))

#     def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
#         """Allocate inference cache for efficient generation"""
#         return {
#             i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
#             for i, layer in enumerate(self.layers)
#         }

#     def forward(self, input_ids=None, hidden_states=None, inference_params=None, **mixer_kwargs):
#         """
#         Forward pass through the mixer model
#         """
#         if hidden_states is not None:
#             x = hidden_states
#         elif input_ids is not None and self.embedding is not None:
#             x = self.embedding(input_ids)
#         else:
#             raise ValueError("Either input_ids (with embedding) or hidden_states must be provided")

#         residual = None
        
#         for layer in self.layers:
#             x, residual = layer(x, residual, inference_params=inference_params, **mixer_kwargs)
        
#         if not self.fused_add_norm:
#             residual = (x + residual) if residual is not None else x
#             x = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
#         else:
#             x = layer_norm_fn(
#                 x,
#                 self.norm_f.weight,
#                 self.norm_f.bias,
#                 eps=self.norm_f.eps,
#                 residual=residual,
#                 prenorm=False,
#                 residual_in_fp32=self.residual_in_fp32,
#                 is_rms_norm=isinstance(self.norm_f, RMSNorm)
#             )
        
#         return x


# # ------------------------ Blocks ------------------------ #
# class ResidualFFN(nn.Module):
#     """LayerNorm -> GELU MLP -> residual add. Keeps sequence width, adds nonlinearity."""
#     def __init__(self, d_model: int, mult: int = 4, p_drop: float = 0.3) -> None:
#         super().__init__()
#         self.norm = nn.LayerNorm(d_model)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, d_model * mult),
#             nn.GELU(),
#             nn.Dropout(p_drop),
#             nn.Linear(d_model * mult, d_model),
#             nn.Dropout(p_drop),
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return x + self.ffn(self.norm(x))


# # ------------------------ Model ------------------------ #
# class QuantumCircuitModel(nn.Module):
#     """
#     Input:  x [B, d_state]  (flattened [real; imag] unitary)
#     Output: y [B, MAX_GATES*4] where each row is [gate_id, qubit, angle_norm, target]

#     Pipeline
#     --------
#     1) LayerNorm(d_state)
#     2) Linear(d_state -> L*d_model), reshape to [B, L, d_model]
#     3) MixerModel sequence processing (enhanced Mamba/Mamba2 layers)
#     4) LayerNorm + ResidualFFN
#     5) Linear(d_model -> 4) per row
#     6) tanh on angle column for [-1, 1] range; other columns are raw

#     Notes
#     -----
#     - L should equal the number of rows you want to predict (typically MAX_GATES).
#     - We flatten [B, L, 4] -> [B, L*4] to match training targets.
#     - Enhanced with production-ready MixerModel instead of basic Mamba
#     """
#     def __init__(
#         self,
#         d_state: int,
#         train_gates: int,
#         mamba_d_model: int = 1024,
#         mamba_d_state: int = 128,
#         mamba_layers: int = 2,
#         d_conv: int = 4,
#         expand: int = 2,
#         p_drop: float = 0.3,
#         # Enhanced MixerModel parameters
#         ssm_layer: str = "Mamba1",      # "Mamba1" or "Mamba2"
#         d_intermediate: int = None,     # MLP hidden dim, defaults to mamba_d_model * 4
#         attn_layer_idx: list = None,    # Layer indices to use attention instead of SSM
#         rms_norm: bool = False,         # Use RMSNorm instead of LayerNorm
#         fused_add_norm: bool = False,   # Use fused operations for speed
#         residual_in_fp32: bool = False, # Compute residuals in fp32 for stability
#     ) -> None:
#         super().__init__()
#         self.num_gates = int(train_gates)
#         self.out_per_gate = 4
#         self.d_model = mamba_d_model
#         self.mamba_layers = mamba_layers
#         self.ssm_layer = ssm_layer

#         # Set default intermediate dimension
#         if d_intermediate is None:
#             d_intermediate = mamba_d_model * 4

#         # 1) normalize input features
#         self.in_norm = nn.LayerNorm(d_state)
#         # 2) project to sequence tokens (L * d_model)
#         self.fc_in = nn.Linear(d_state, self.num_gates * mamba_d_model)
        
#         # 3) Enhanced sequence modeling with MixerModel
#         ssm_cfg = {
#             "layer": ssm_layer,
#             "d_state": mamba_d_state,
#             "d_conv": d_conv,
#             "expand": expand,
#         }
        
#         attn_cfg = {
#             "num_heads": max(1, mamba_d_model // 64),
#             "qkv_proj_bias": False,
#             "out_proj_bias": False,
#         }
        
#         self.mixer = MixerModel(
#             d_model=mamba_d_model,
#             n_layer=mamba_layers,
#             d_intermediate=d_intermediate,
#             vocab_size=None,  # No embedding needed
#             ssm_cfg=ssm_cfg,
#             attn_layer_idx=attn_layer_idx or [],
#             attn_cfg=attn_cfg,
#             rms_norm=rms_norm,
#             fused_add_norm=fused_add_norm,
#             residual_in_fp32=residual_in_fp32,
#             include_embedding=False,
#         )
        
#         # 4) stabilization + local nonlinearity
#         self.post_mb_norm = nn.LayerNorm(mamba_d_model)
#         self.block = ResidualFFN(mamba_d_model, mult=2, p_drop=p_drop)  # Reduced from mult=4 to mult=2
#         # 5) 4 numbers per gate row
#         self.fc_out = nn.Linear(mamba_d_model, self.out_per_gate)

#         # Friendly init
#         nn.init.xavier_uniform_(self.fc_in.weight);  nn.init.zeros_(self.fc_in.bias)
#         nn.init.xavier_uniform_(self.fc_out.weight); nn.init.zeros_(self.fc_out.bias)

#         self._printed_once = False

#     def _maybe_log(self, msg: str) -> None:
#         if DEBUG_EVERY_FORWARD or not self._printed_once:
#             logger.info(msg)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         B = x.size(0)
#         self._maybe_log(f"[MODEL] input: {tuple(x.shape)}")

#         x = self.in_norm(x)
#         self._maybe_log(f"[MODEL] after in_norm: {tuple(x.shape)}")

#         x = self.fc_in(x)
#         self._maybe_log(f"[MODEL] after fc_in: {tuple(x.shape)} -> expect [B, {self.num_gates*self.d_model}]")

#         x = x.view(B, self.num_gates, self.d_model)
#         self._maybe_log(f"[MODEL] as seq: {tuple(x.shape)} (L={self.num_gates}, D={self.d_model})")

#         # Enhanced MixerModel processing instead of basic Mamba
#         x = self.mixer(hidden_states=x)
#         self._maybe_log(f"[MODEL] after MixerModel ({self.ssm_layer}, {self.mamba_layers} layers): {tuple(x.shape)}")

#         x = self.post_mb_norm(x)
#         self._maybe_log(f"[MODEL] after post_mb_norm: {tuple(x.shape)}")

#         x = self.block(x)
#         self._maybe_log(f"[MODEL] after ResidualFFN: {tuple(x.shape)}")

#         raw = self.fc_out(x)  # [B, L, 4]
#         self._maybe_log(f"[MODEL] after fc_out: {tuple(raw.shape)}")

#         # Keep angle in [-1, 1]; the rest are raw real values
#         angle = torch.tanh(raw[..., 2])
#         gate_type = raw[..., 0]
#         qubit     = raw[..., 1]
#         target    = raw[..., 3]

#         out = torch.stack([gate_type, qubit, angle, target], dim=-1)  # [B, L, 4]
#         self._maybe_log(f"[MODEL] stacked: {tuple(out.shape)}")

#         out = out.reshape(B, self.num_gates * 4)
#         self._maybe_log(f"[MODEL] final: {tuple(out.shape)}; L={out.size(1)//4}")

#         self._printed_once = True
#         return out

#     def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
#         """Allocate inference cache for efficient generation"""
#         return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

#     def get_model_info(self) -> dict:
#         """Return information about the model architecture"""
#         total_params = sum(p.numel() for p in self.parameters())
#         mixer_params = sum(p.numel() for p in self.mixer.parameters())
#         mlp_params = sum(p.numel() for p in self.block.parameters())
        
#         return {
#             "total_parameters": total_params,
#             "mixer_parameters": mixer_params,
#             "mlp_parameters": mlp_params,
#             "mamba_layers": self.mamba_layers,
#             "d_model": self.d_model,
#             "architecture": f"MixerModel ({self.ssm_layer})",
#             "ssm_layer": self.ssm_layer,
#             "complexity": "O(n) linear scaling"
#         }


# # ------------------------ LR Scheduler ------------------------ #
# class WarmupCosine:
#     """
#     Linear warmup for 'warmup_epochs', then cosine decay to ~0 by 'total_epochs'.
#     Call .step(epoch) once per epoch BEFORE your training loop for that epoch.
#     """
#     def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int, total_epochs: int, base_lr: float) -> None:
#         self.opt = optimizer
#         self.warm = max(1, int(warmup_epochs))
#         self.total = max(self.warm + 1, int(total_epochs))
#         self.base = float(base_lr)

#     def step(self, epoch: int) -> None:
#         if epoch < self.warm:
#             lr = self.base * float(epoch + 1) / float(self.warm)
#         else:
#             t = (epoch - self.warm) / max(1, (self.total - self.warm))
#             lr = 0.5 * self.base * (1.0 + math.cos(math.pi * t))
#         for pg in self.opt.param_groups:
#             pg["lr"] = lr
#         logger.debug(f"[LR] epoch={epoch} lr={lr:.6e}")


# # ------------------------ Factory Functions ------------------------ #
# def create_enhanced_quantum_model(d_state: int, train_gates: int, **kwargs) -> QuantumCircuitModel:
#     """
#     Factory function to create quantum circuit model with enhanced defaults
    
#     Usage examples:
#     # Basic usage (backward compatible)
#     model = create_enhanced_quantum_model(d_state=1024, train_gates=30)
    
#     # Use Mamba2 with more layers
#     model = create_enhanced_quantum_model(
#         d_state=1024, train_gates=30,
#         ssm_layer="Mamba2", mamba_layers=4
#     )
    
#     # Hybrid model with attention layers
#     model = create_enhanced_quantum_model(
#         d_state=1024, train_gates=30,
#         mamba_layers=6, attn_layer_idx=[2, 4]
#     )
#     """
#     default_kwargs = {
#         'mamba_d_model': 1024,
#         'mamba_d_state': 128,
#         'mamba_layers': 2,
#         'd_conv': 4,
#         'expand': 2,
#         'p_drop': 0.3,
#         'ssm_layer': 'Mamba1',
#         'd_intermediate': None,
#         'attn_layer_idx': None,
#         'rms_norm': False,
#         'fused_add_norm': False,
#         'residual_in_fp32': False,
#     }
#     default_kwargs.update(kwargs)
    
#     model = QuantumCircuitModel(
#         d_state=d_state,
#         train_gates=train_gates,
#         **default_kwargs
#     )
    
#     # Log model information
#     info = model.get_model_info()
#     logger.info(f"[MODEL] Created Enhanced Quantum Circuit Model:")
#     logger.info(f"[MODEL]   Architecture: {info['architecture']}")
#     logger.info(f"[MODEL]   Total parameters: {info['total_parameters']:,}")
#     logger.info(f"[MODEL]   Mixer parameters: {info['mixer_parameters']:,} ({100*info['mixer_parameters']/info['total_parameters']:.1f}%)")
#     logger.info(f"[MODEL]   MLP parameters: {info['mlp_parameters']:,} ({100*info['mlp_parameters']/info['total_parameters']:.1f}%)")
#     logger.info(f"[MODEL]   Layers: {info['mamba_layers']}")
#     logger.info(f"[MODEL]   SSM Layer: {info['ssm_layer']}")
    
#     return model


# __all__ = [
#     "ResidualFFN",
#     "QuantumCircuitModel",
#     "WarmupCosine", 
#     "create_enhanced_quantum_model",
#     "MixerModel",
#     "GradScaler",
#     "autocast",
#     "AMP_DTYPE",
#     "MAX_GATES",
# ]

#Changing the linear layer + adding more tests:
# model.py
"""
Enhanced Models and Schedulers with Debug and Verification
---------------------------------------------------------
- Enhanced input processing to address unitary compression bottleneck
- Weighted loss to balance parameter scales
- Optional physics-informed constraints
- Production-ready MixerModel architecture
- Extensive debugging and verification utilities
- ResidualFFN: small pre-norm residual MLP used after the sequence block
- QuantumCircuitModel: Enhanced MixerModel-based sequence regressor over gate rows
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
import copy
from functools import partial
from typing import Optional, Dict, Any, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Import MixerModel components
try:
    from mamba_ssm.modules.mamba_simple import Mamba
    from mamba_ssm.modules.mamba2 import Mamba2
    from mamba_ssm.modules.mha import MHA
    from mamba_ssm.modules.mlp import GatedMLP
    from mamba_ssm.modules.block import Block
except ImportError as e:
    raise ImportError("Install mamba-ssm: pip install mamba-ssm") from e

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

from qutils import MAX_GATES

# Mixed precision knobs (importable by train.py)
from torch.amp import GradScaler,autocast  # re-exported for convenience  # noqa: F401
AMP_DTYPE = torch.float16  # set to None in train.py to disable mixed precision

# Debug toggle
DEBUG_EVERY_FORWARD: bool = bool(int(os.getenv("DEBUG_EVERY_FORWARD", "0")))

logger = logging.getLogger(__name__)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)


# ------------------------ Debug & Verification Utilities ------------------------ #
class ModelValidator:
    """Comprehensive validation utilities for quantum circuit models"""
    
    @staticmethod
    def validate_tensor_shapes(tensor: torch.Tensor, expected_shape: tuple, 
                              name: str = "tensor") -> bool:
        """Validate tensor has expected shape"""
        if tuple(tensor.shape) != expected_shape:
            logger.error(f"[VALIDATION] {name} shape mismatch: got {tuple(tensor.shape)}, expected {expected_shape}")
            return False
        return True
    
    @staticmethod
    def check_tensor_health(tensor: torch.Tensor, name: str = "tensor") -> Dict[str, Any]:
        """Check tensor for NaN, Inf, and extreme values"""
        health = {
            "has_nan": torch.isnan(tensor).any().item(),
            "has_inf": torch.isinf(tensor).any().item(),
            "min": tensor.min().item(),
            "max": tensor.max().item(),
            "mean": tensor.mean().item(),
            "std": tensor.std().item(),
        }
        
        if health["has_nan"]:
            logger.warning(f"[HEALTH] {name} contains NaN values")
        if health["has_inf"]:
            logger.warning(f"[HEALTH] {name} contains Inf values")
        if abs(health["mean"]) > 100:
            logger.warning(f"[HEALTH] {name} has large mean: {health['mean']:.3f}")
        if health["std"] > 20:
            logger.warning(f"[HEALTH] {name} has large std: {health['std']:.3f}")
            
        return health
    
    @staticmethod
    def validate_unitary_input(tensor: torch.Tensor, num_qubits: int) -> bool:
        """Validate flattened unitary input has correct dimensions"""
        expected_size = 2 ** (2 * num_qubits) * 2  # real + imag parts
        if tensor.numel() != expected_size:
            logger.error(f"[VALIDATION] Unitary input size mismatch: got {tensor.numel()}, expected {expected_size}")
            return False
        return True
    
    @staticmethod
    def validate_gate_parameters(gate_outputs: torch.Tensor, num_qubits: int) -> Dict[str, Any]:
        """Validate gate parameter outputs are in reasonable ranges"""
        B, fourL = gate_outputs.shape
        L = fourL // 4
        params = gate_outputs.view(B, L, 4)
        
        gate_types = params[..., 0]
        qubits = params[..., 1]  
        angles = params[..., 2]
        targets = params[..., 3]
        
        # Check for NaN/Inf values first
        has_nan = torch.isnan(gate_outputs).any().item()
        has_inf = torch.isinf(gate_outputs).any().item()
        
        if has_nan or has_inf:
            validation = {
                "gate_type_range": ("nan/inf", "nan/inf"),
                "qubit_range": ("nan/inf", "nan/inf"),
                "angle_range": ("nan/inf", "nan/inf"),
                "target_range": ("nan/inf", "nan/inf"),
                "angle_in_bounds": False,
                "reasonable_gate_types": False,
                "reasonable_qubits": False,
                "has_nan": has_nan,
                "has_inf": has_inf
            }
            
            if has_nan:
                logger.warning(f"[VALIDATION] Model outputs contain NaN values - model instability detected")
            if has_inf:
                logger.warning(f"[VALIDATION] Model outputs contain Inf values - model instability detected")
                
            return validation
        
        # Safe computation of min/max only when no NaN/Inf values
        try:
            validation = {
                "gate_type_range": (gate_types.min().item(), gate_types.max().item()),
                "qubit_range": (qubits.min().item(), qubits.max().item()),
                "angle_range": (angles.min().item(), angles.max().item()),
                "target_range": (targets.min().item(), targets.max().item()),
                "angle_in_bounds": (angles.min().item() >= -1.1 and angles.max().item() <= 1.1),
                "reasonable_gate_types": (gate_types.min().item() >= -5 and gate_types.max().item() <= 15),
                "reasonable_qubits": (qubits.min().item() >= -2 and qubits.max().item() <= num_qubits + 1),
                "has_nan": False,
                "has_inf": False
            }
            
            if not validation["angle_in_bounds"]:
                logger.warning(f"[VALIDATION] Angles out of expected [-1,1] range: {validation['angle_range']}")
            if not validation["reasonable_gate_types"]:
                logger.debug(f"[VALIDATION] Gate types in learning range: {validation['gate_type_range']} (expected during training)")
            if not validation["reasonable_qubits"]:
                logger.debug(f"[VALIDATION] Qubits in learning range: {validation['qubit_range']} (expected during training)")
                
        except Exception as e:
            logger.error(f"[VALIDATION] Failed to compute parameter ranges: {e}")
            validation = {
                "gate_type_range": ("error", "error"),
                "qubit_range": ("error", "error"), 
                "angle_range": ("error", "error"),
                "target_range": ("error", "error"),
                "angle_in_bounds": False,
                "reasonable_gate_types": False,
                "reasonable_qubits": False,
                "has_nan": has_nan,
                "has_inf": has_inf
            }
            
        return validation


class DebugTracker:
    """Track debugging information across forward passes"""
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.forward_count = 0
        self.layer_outputs = {}
        self.gradient_norms = {}
        
    def log_layer_output(self, layer_name: str, tensor: torch.Tensor):
        """Log layer output statistics"""
        if not self.enabled:
            return
            
        health = ModelValidator.check_tensor_health(tensor, layer_name)
        self.layer_outputs[layer_name] = health
        
        if self.forward_count < 3 or DEBUG_EVERY_FORWARD:
            logger.debug(f"[DEBUG] {layer_name}: shape={tuple(tensor.shape)}, "
                        f"mean={health['mean']:.4f}, std={health['std']:.4f}")
    
    def log_gradient_norm(self, name: str, param: torch.Tensor):
        """Log gradient norms for parameters"""
        if not self.enabled or param.grad is None:
            return
            
        grad_norm = param.grad.norm().item()
        self.gradient_norms[name] = grad_norm
        
        if grad_norm > 10.0:
            logger.warning(f"[GRADIENTS] Large gradient norm for {name}: {grad_norm:.6f}")
        elif grad_norm < 1e-6:
            logger.warning(f"[GRADIENTS] Very small gradient norm for {name}: {grad_norm:.6f}")
    
    def increment_forward(self):
        """Increment forward pass counter"""
        self.forward_count += 1
        if self.forward_count == 1:
            logger.info("[DEBUG] First forward pass - enabling detailed logging")


# ------------------------ MixerModel Components ------------------------ #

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
    """Create a mixer block (Mamba, Mamba2, or MHA) with validation"""
    if ssm_cfg is None:
        ssm_cfg = {}
    if attn_layer_idx is None:
        attn_layer_idx = []
    if attn_cfg is None:
        attn_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    
    # Validate inputs
    assert d_model > 0, f"d_model must be positive, got {d_model}"
    assert d_intermediate >= 0, f"d_intermediate must be non-negative, got {d_intermediate}"
    
    if layer_idx not in attn_layer_idx:
        # Create SSM layer (Mamba1 or Mamba2)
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
        logger.debug(f"[BLOCK] Creating {ssm_layer} block for layer {layer_idx}")
    else:
        # Create attention layer
        mixer_cls = partial(MHA, layer_idx=layer_idx, **attn_cfg, **factory_kwargs)
        logger.debug(f"[BLOCK] Creating MHA block for layer {layer_idx}")
    
    # Normalization layer
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    
    # MLP layer
    if d_intermediate == 0:
        mlp_cls = nn.Identity
        logger.debug(f"[BLOCK] No MLP for layer {layer_idx} (d_intermediate=0)")
    else:
        mlp_cls = partial(
            GatedMLP, hidden_features=d_intermediate, out_features=d_model, **factory_kwargs
        )
        logger.debug(f"[BLOCK] MLP with hidden_features={d_intermediate} for layer {layer_idx}")
    
    try:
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
    except Exception as e:
        logger.error(f"[BLOCK] Failed to create block for layer {layer_idx}: {e}")
        raise


def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,
):
    """Weight initialization following GPT-2/Mamba conventions with validation"""
    if isinstance(module, nn.Linear):
        # Validate weight dimensions before initialization
        fan_in, fan_out = module.weight.shape[1], module.weight.shape[0]
        logger.debug(f"[INIT] Linear layer: fan_in={fan_in}, fan_out={fan_out}")
        
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
                
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)
        logger.debug(f"[INIT] Embedding layer initialized with std={initializer_range}")

    if rescale_prenorm_residual:
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                original_std = p.std().item()
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)
                new_std = p.std().item()
                logger.debug(f"[INIT] Rescaled {name}: {original_std:.6f} -> {new_std:.6f}")


class MixerModel(nn.Module):
    """
    Integrated MixerModel supporting Mamba1, Mamba2, and MHA layers with debugging
    """
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        d_intermediate: int,
        vocab_size: int = None,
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
        include_embedding=False,
    ) -> None:
        # Validate initialization parameters
        assert d_model > 0, f"d_model must be positive, got {d_model}"
        assert n_layer > 0, f"n_layer must be positive, got {n_layer}"
        assert d_intermediate >= 0, f"d_intermediate must be non-negative, got {d_intermediate}"
        
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.n_layer = n_layer
        self.residual_in_fp32 = residual_in_fp32
        self.include_embedding = include_embedding
        
        self.debug_tracker = DebugTracker(enabled=False)

        # Optional embedding layer (not needed for quantum circuits)
        if include_embedding and vocab_size is not None:
            self.embedding = nn.Embedding(vocab_size, d_model, **factory_kwargs)
            logger.debug(f"[MIXER] Created embedding: vocab_size={vocab_size}, d_model={d_model}")
        else:
            self.embedding = None

        # Fused add norm setup with fallback normalization
        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                logger.warning("[MIXER] Triton LayerNorm not available, disabling fused_add_norm")
                self.fused_add_norm = False
                # Add extra normalization layers when fused ops aren't available
                self.extra_norm = (nn.LayerNorm if not rms_norm else RMSNorm)(
                    d_model, eps=norm_epsilon, **factory_kwargs
                )
                logger.info("[MIXER] Added extra normalization layer for stability")
            else:
                self.extra_norm = None
        else:
            self.extra_norm = None

        # Create mixer layers with validation
        logger.info(f"[MIXER] Creating {n_layer} mixer layers with d_model={d_model}, d_intermediate={d_intermediate}")
        self.layers = nn.ModuleList([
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
        ])
        
        # Mamba blocks already have internal normalization - no need for extra layer norms
        self.layer_norms = None

        # Final normalization
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model, eps=norm_epsilon, **factory_kwargs
        )

        # Initialize weights if specified
        if initializer_cfg is not None:
            logger.debug("[MIXER] Applying custom weight initialization")
            self.apply(partial(_init_weights, n_layer=n_layer, **initializer_cfg))

        # Log total parameters
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"[MIXER] Created MixerModel with {total_params:,} parameters")

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        """Allocate inference cache for efficient generation"""
        logger.debug(f"[MIXER] Allocating inference cache: batch_size={batch_size}, max_seqlen={max_seqlen}")
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    def forward(self, input_ids=None, hidden_states=None, inference_params=None, **mixer_kwargs):
        """Forward pass through the mixer model with debugging"""
        self.debug_tracker.increment_forward()
        
        if hidden_states is not None:
            x = hidden_states
            self.debug_tracker.log_layer_output("mixer_input_hidden", x)
        elif input_ids is not None and self.embedding is not None:
            x = self.embedding(input_ids)
            self.debug_tracker.log_layer_output("mixer_input_embedded", x)
        else:
            raise ValueError("Either input_ids (with embedding) or hidden_states must be provided")

        # Validate input shape
        B, L, D = x.shape
        if D != self.d_model:
            raise ValueError(f"Input d_model mismatch: got {D}, expected {self.d_model}")
        
        residual = None
        
        # Pass through mixer layers with debugging
        for i, layer in enumerate(self.layers):
            x_before = x
            
            x, residual = layer(x, residual, inference_params=inference_params, **mixer_kwargs)
            
            # Lightweight stability check (only for extreme cases)
            x_max = x.abs().max().item()
            if x_max > 10.0:  # Only check for severe instability
                if not hasattr(self, f'_stability_warned_{i}'):
                    logger.warning(f"[MIXER] Layer {i} unstable (max={x_max:.1f}) - consider gradient clipping")
                    setattr(self, f'_stability_warned_{i}', True)
            
            # Check for layer output health
            self.debug_tracker.log_layer_output(f"mixer_layer_{i}", x)
            
            # Validate shapes haven't changed unexpectedly
            if x.shape != x_before.shape:
                logger.warning(f"[MIXER] Shape changed in layer {i}: {x_before.shape} -> {x.shape}")
        
        # Final normalization with optional extra normalization
        if not self.fused_add_norm:
            residual = (x + residual) if residual is not None else x
            x = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
            # Apply extra normalization if needed for stability
            if self.extra_norm is not None:
                x = self.extra_norm(x)
        else:
            x = layer_norm_fn(
                x,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
                is_rms_norm=isinstance(self.norm_f, RMSNorm)
            )
        
        self.debug_tracker.log_layer_output("mixer_output", x)
        return x


# ------------------------ Enhanced Input Processing ------------------------ #
class EnhancedUnitaryEncoder(nn.Module):
    """
    Enhanced input processing with extensive validation and debugging
    """
    def __init__(self, d_state: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        
        # Validate parameters
        assert d_state > 0, f"d_state must be positive, got {d_state}"
        assert output_dim > 0, f"output_dim must be positive, got {output_dim}"
        assert 0 <= dropout < 1, f"dropout must be in [0,1), got {dropout}"
        
        self.d_state = d_state
        self.output_dim = output_dim
        
        # Multi-layer processing with gradual expansion to prevent instability
        # Use progressive expansion: 32 -> 256 -> 1024 -> 15360
        hidden_dim1 = min(256, d_state * 8)  # First expansion: 32 -> 256
        hidden_dim2 = min(1024, hidden_dim1 * 4)  # Second expansion: 256 -> 1024  
        
        self.norm_input = nn.LayerNorm(d_state)
        self.encoder = nn.Sequential(
            nn.Linear(d_state, hidden_dim1),
            nn.LayerNorm(hidden_dim1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.LayerNorm(hidden_dim2),
            nn.GELU(), 
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, output_dim),
            nn.LayerNorm(output_dim)  # Final normalization for stability
        )
        
        # Residual connection if dimensions match
        self.use_residual = (d_state == output_dim)
        if not self.use_residual and d_state != output_dim:
            self.projection = nn.Linear(d_state, output_dim)
        
        # Initialize weights for stable training with conservative scaling
        for i, module in enumerate(self.encoder):
            if isinstance(module, nn.Linear):
                # Use smaller gain for large expansions to prevent instability
                expansion_factor = module.out_features / module.in_features
                if expansion_factor > 4:
                    nn.init.xavier_uniform_(module.weight, gain=0.1)
                else:
                    nn.init.xavier_uniform_(module.weight, gain=0.5)
                nn.init.zeros_(module.bias)
                logger.debug(f"[ENCODER] Initialized linear layer {i}: {module.in_features}->{module.out_features} (expansion: {expansion_factor:.1f}x)")
        
        self.debug_tracker = DebugTracker(enabled=False)
        
        # Log architecture
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"[ENCODER] Created enhanced encoder: {d_state} -> {hidden_dim1} -> {hidden_dim2} -> {output_dim} ({total_params:,} params)")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.debug_tracker.increment_forward()
        
        # Validate input
        if not ModelValidator.validate_tensor_shapes(x, (x.size(0), self.d_state), "encoder_input"):
            raise ValueError(f"Input shape mismatch: got {x.shape}, expected [*, {self.d_state}]")
        
        # Check input health
        input_health = ModelValidator.check_tensor_health(x, "encoder_input")
        self.debug_tracker.log_layer_output("encoder_input", x)
        
        # Forward pass with debugging
        x_norm = self.norm_input(x)
        self.debug_tracker.log_layer_output("encoder_normalized", x_norm)
        
        encoded = self.encoder(x_norm)
        self.debug_tracker.log_layer_output("encoder_processed", encoded)
        
        # Add residual connection when possible
        if self.use_residual:
            output = encoded + x
            self.debug_tracker.log_layer_output("encoder_residual", output)
        elif hasattr(self, 'projection'):
            projected = self.projection(x)
            output = encoded + projected
            self.debug_tracker.log_layer_output("encoder_projected_residual", output)
        else:
            output = encoded
        
        # Validate output health
        ModelValidator.check_tensor_health(output, "encoder_output")
        
        return output


# # ------------------------ Weighted Loss Function ------------------------ #
# class WeightedQuantumLoss(nn.Module):
#     """
#     Weighted MSE loss with comprehensive validation and debugging
#     """
#     def __init__(self, 
#                  gate_weight: float = 0.1,
#                  qubit_weight: float = 0.3,
#                  angle_weight: float = 1.0,
#                  target_weight: float = 0.3,
#                  device: str = 'cuda',
#                 num_qubits: int = 5):
#         super().__init__()
        
#         # Validate weights
#         weights = [gate_weight, qubit_weight, angle_weight, target_weight]
#         assert all(w > 0 for w in weights), f"All weights must be positive, got {weights}"
        
#         self.register_buffer('param_weights', torch.tensor(weights))
#         self.num_qubits = num_qubits
#         logger.info(f"[LOSS] Weighted loss weights: gate={gate_weight}, qubit={qubit_weight}, "
#                    f"angle={angle_weight}, target={target_weight}")
        
#     def forward(self, predictions: torch.Tensor, targets: torch.Tensor, 
#                 mask: torch.Tensor) -> torch.Tensor:
#         """
#         Compute weighted loss with validation
#         """
#         B, fourL = predictions.shape
#         L = fourL // 4
        
#         # Validate inputs
#         assert predictions.shape == targets.shape, f"Shape mismatch: pred {predictions.shape} vs target {targets.shape}"
#         assert mask.shape == predictions.shape, f"Mask shape mismatch: {mask.shape} vs {predictions.shape}"
#         assert fourL % 4 == 0, f"Output dimension must be divisible by 4, got {fourL}"
        
#         # Check for problematic values
#         pred_health = ModelValidator.check_tensor_health(predictions, "loss_predictions")
#         tgt_health = ModelValidator.check_tensor_health(targets, "loss_targets")
        
#         if pred_health["has_nan"] or pred_health["has_inf"]:
#             logger.error("[LOSS] Predictions contain NaN or Inf values!")
        
#         # Reshape to [B, L, 4] for parameter-wise weighting
#         pred_reshaped = predictions.view(B, L, 4)
#         tgt_reshaped = targets.view(B, L, 4)
#         mask_reshaped = mask.view(B, L, 4)
        
#         # Validate parameter ranges
#         validation = ModelValidator.validate_gate_parameters(predictions, num_qubits=self.num_qubits)
        
#         # Compute per-parameter squared errors
#         squared_errors = (pred_reshaped - tgt_reshaped) ** 2
        
#         # Apply parameter weights
#         weighted_errors = squared_errors * self.param_weights.unsqueeze(0).unsqueeze(0)
        
#         # Apply mask and compute mean
#         masked_errors = weighted_errors * mask_reshaped
#         total_error = masked_errors.sum()
#         valid_count = mask_reshaped.sum()
        
#         if valid_count == 0:
#             logger.warning("[LOSS] No valid elements in mask!")
#             return torch.tensor(0.0, device=predictions.device, requires_grad=True)
        
#         loss = total_error / valid_count.clamp_min(1.0)
        
#         # Log loss components for debugging
#         per_param_loss = (masked_errors.sum(dim=[0,1]) / mask_reshaped.sum(dim=[0,1]).clamp_min(1.0))
#         logger.debug(f"[LOSS] Per-parameter losses: gate={per_param_loss[0]:.6f}, "
#                     f"qubit={per_param_loss[1]:.6f}, angle={per_param_loss[2]:.6f}, target={per_param_loss[3]:.6f}")
        
#         return loss


# ------------------------ Weighted Loss Function ------------------------ #
class WeightedQuantumLoss(nn.Module):
    """
    Weighted MSE loss with comprehensive validation and debugging.
    NOTE: We always co-locate weights, targets, and mask to predictions.device/dtype.
    """
    def __init__(
        self,
        gate_weight: float = 1.0,
        qubit_weight: float = 0.3,
        angle_weight: float = 1.0,
        target_weight: float = 0.3,
        num_qubits: int = 2,
    ):
        super().__init__()

        # Validate weights
        weights = [gate_weight, qubit_weight, angle_weight, target_weight]
        assert all(w > 0 for w in weights), f"All weights must be positive, got {weights}"

        # Keep as a buffer (device/dtype will be synced in forward)
        self.register_buffer("param_weights", torch.tensor(weights, dtype=torch.float32))
        self.num_qubits = num_qubits

        logger.info(
            f"[LOSS] Weighted loss weights: gate={gate_weight}, qubit={qubit_weight}, "
            f"angle={angle_weight}, target={target_weight}"
        )

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted loss with validation.
        predictions, targets: [B, 4L]
        mask:                 [B, 4L]  (1 for valid, 0 for padded)
        """
        # ---- device & dtype co-location ----
        dev = predictions.device
        dt  = predictions.dtype

        if targets.device != dev:
            targets = targets.to(dev)
        if mask.device != dev:
            mask = mask.to(dev)

        # Make sure weights match predictions' device/dtype
        weights = self.param_weights.to(dev, dtype=dt)

        # ---- shape checks ----
        B, fourL = predictions.shape
        assert predictions.shape == targets.shape, f"Shape mismatch: pred {predictions.shape} vs target {targets.shape}"
        assert mask.shape == predictions.shape,     f"Mask shape mismatch: {mask.shape} vs {predictions.shape}"
        assert fourL % 4 == 0,                      f"Output dimension must be divisible by 4, got {fourL}"
        L = fourL // 4

        # Optional health checks
        pred_health = ModelValidator.check_tensor_health(predictions, "loss_predictions")
        tgt_health  = ModelValidator.check_tensor_health(targets, "loss_targets")
        if pred_health["has_nan"] or pred_health["has_inf"]:
            logger.error("[LOSS] Predictions contain NaN or Inf values!")

        # ---- reshape to [B, L, 4] ----
        pred = predictions.view(B, L, 4)
        tgt  = targets.view(B, L, 4)
        msk  = mask.view(B, L, 4).to(dtype=dt)

        # Skip expensive validation in training for efficiency

        # ---- weighted, masked MSE ----
        sq_err = (pred - tgt).pow(2)                                  # [B, L, 4]
        w      = weights.view(1, 1, 4)                                 # [1, 1, 4]
        w_err  = sq_err * w                                            # [B, L, 4]
        masked = w_err * msk                                           # [B, L, 4]

        valid = msk.sum().clamp_min(1.0)                               # scalar
        loss  = masked.sum() / valid

        # Debug (safe: convert to float)
        per_param_loss = (masked.sum(dim=(0, 1)) / msk.sum(dim=(0, 1)).clamp_min(1.0))
        logger.debug(
            "[LOSS] Per-param: gate=%.6f qubit=%.6f angle=%.6f target=%.6f",
            float(per_param_loss[0]), float(per_param_loss[1]),
            float(per_param_loss[2]), float(per_param_loss[3])
        )

        return loss

# ------------------------ Blocks ------------------------ #
class ResidualFFN(nn.Module):
    """LayerNorm -> GELU MLP -> residual add with debugging"""
    def __init__(self, d_model: int, mult: int = 4, p_drop: float = 0.3) -> None:
        super().__init__()
        
        assert d_model > 0, f"d_model must be positive, got {d_model}"
        assert mult > 0, f"mult must be positive, got {mult}"
        assert 0 <= p_drop < 1, f"p_drop must be in [0,1), got {p_drop}"
        
        self.d_model = d_model
        self.mult = mult
        
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * mult),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(d_model * mult, d_model),
            nn.Dropout(p_drop),
        )
        
        # Initialize weights
        for module in self.ffn:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
        self.debug_tracker = DebugTracker(enabled=False)
        
        total_params = sum(p.numel() for p in self.parameters())
        logger.debug(f"[FFN] Created ResidualFFN: d_model={d_model}, mult={mult}, dropout={p_drop} ({total_params:,} params)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.debug_tracker.increment_forward()
        
        # Validate input
        if x.size(-1) != self.d_model:
            raise ValueError(f"Input d_model mismatch: got {x.size(-1)}, expected {self.d_model}")
        
        self.debug_tracker.log_layer_output("ffn_input", x)
        
        normed = self.norm(x)
        self.debug_tracker.log_layer_output("ffn_normed", normed)
        
        processed = self.ffn(normed)
        self.debug_tracker.log_layer_output("ffn_processed", processed)
        
        output = x + processed
        self.debug_tracker.log_layer_output("ffn_output", output)
        
        return output


# ------------------------ Enhanced Model ------------------------ #
class QuantumCircuitModel(nn.Module):
    """
    Enhanced Quantum Circuit Model with comprehensive debugging and validation
    """
    def __init__(
        self,
        d_state: int,
        train_gates: int,
        num_qubits: int = 2,  # Added for validation
        mamba_d_model: int = 512,  # Match checkpoint dimensions
        mamba_d_state: int = 64,   # Match checkpoint dimensions
        mamba_layers: int = 2,
        d_conv: int = 4,
        expand: int = 2,
        p_drop: float = 0.2,  # Increased dropout to prevent overfitting
        # Enhanced MixerModel parameters
        ssm_layer: str = "Mamba1",
        d_intermediate: int = None,
        attn_layer_idx: list = None,
        rms_norm: bool = False,
        fused_add_norm: bool = True,
        residual_in_fp32: bool = True,
        # Enhanced features
        use_enhanced_encoder: bool = False,
        encoder_dropout: float = 0.2,
        enable_unitarity_loss: bool = False,
        unitarity_weight: float = 0.01,
    ) -> None:
        super().__init__()
        
        # Validate all parameters
        assert d_state > 0, f"d_state must be positive, got {d_state}"
        assert train_gates > 0, f"train_gates must be positive, got {train_gates}"
        assert num_qubits > 0, f"num_qubits must be positive, got {num_qubits}"
        assert mamba_d_model > 0, f"mamba_d_model must be positive, got {mamba_d_model}"
        assert mamba_d_state > 0, f"mamba_d_state must be positive, got {mamba_d_state}"
        assert mamba_layers > 0, f"mamba_layers must be positive, got {mamba_layers}"
        assert d_conv > 0, f"d_conv must be positive, got {d_conv}"
        assert expand > 0, f"expand must be positive, got {expand}"
        assert 0 <= p_drop < 1, f"p_drop must be in [0,1), got {p_drop}"
        assert ssm_layer in ["Mamba1", "Mamba2"], f"Invalid ssm_layer: {ssm_layer}"
        
        # Validate unitary input dimensions
        expected_unitary_size = 2 ** (2 * num_qubits) * 2  # real + imag
        if d_state != expected_unitary_size:
            logger.warning(f"[MODEL] d_state={d_state} doesn't match expected unitary size={expected_unitary_size} for {num_qubits} qubits")
        
        self.num_gates = int(train_gates)
        self.d_state = d_state
        self.out_per_gate = 4
        self.d_model = mamba_d_model
        self.mamba_layers = mamba_layers
        self.ssm_layer = ssm_layer
        self.num_qubits = num_qubits
        self.enable_unitarity_loss = enable_unitarity_loss
        self.unitarity_weight = unitarity_weight

        # Set default intermediate dimension
        if d_intermediate is None:
            d_intermediate = mamba_d_model * 4

        # Initialize debug tracker
        self.debug_tracker = DebugTracker(enabled=False)
        self.validator = ModelValidator()
        
        # Enhanced input processing
        if use_enhanced_encoder:
            self.input_encoder = EnhancedUnitaryEncoder(
                d_state=d_state,
                output_dim=self.num_gates * mamba_d_model,
                dropout=encoder_dropout
            )
            logger.info(f"[MODEL] Using enhanced unitary encoder")
        else:
            self.input_encoder = nn.Sequential(
                nn.LayerNorm(d_state),
                nn.Linear(d_state, self.num_gates * mamba_d_model)
            )
            # Initialize weights properly for stability
            for module in self.input_encoder:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
            logger.info(f"[MODEL] Using basic unitary encoder with proper initialization")
        
        # Enhanced sequence modeling with MixerModel
        ssm_cfg = {
            "layer": ssm_layer,
            "d_state": mamba_d_state,
            "d_conv": d_conv,
            "expand": expand,
        }
        
        attn_cfg = {
            "num_heads": max(1, mamba_d_model // 64),
            "qkv_proj_bias": False,
            "out_proj_bias": False,
        }
        
        logger.info(f"[MODEL] Creating MixerModel: {mamba_layers} layers, {ssm_layer}, d_model={mamba_d_model}")
        self.mixer = MixerModel(
            d_model=mamba_d_model,
            n_layer=mamba_layers,
            d_intermediate=d_intermediate,
            vocab_size=None,
            ssm_cfg=ssm_cfg,
            attn_layer_idx=attn_layer_idx or [],
            attn_cfg=attn_cfg,
            rms_norm=rms_norm,
            fused_add_norm=fused_add_norm,
            residual_in_fp32=residual_in_fp32,
            include_embedding=False,
        )
        
        # Post-processing layers (simplified for efficiency)
        self.mixer_dropout = nn.Dropout(p_drop)
        self.block = ResidualFFN(mamba_d_model, mult=2, p_drop=p_drop)  # Reduced from mult=4 to mult=2
        self.final_norm = nn.LayerNorm(mamba_d_model)  # Keep only final normalization
        
        
        # Output generation
        self.fc_out = nn.Linear(mamba_d_model, self.out_per_gate)

        # Initialize remaining components with smaller scale to prevent saturation
        nn.init.xavier_uniform_(self.fc_out.weight, gain=0.1)  # Much smaller initialization
        nn.init.zeros_(self.fc_out.bias)
        
        # ResidualFFN already initializes itself in __init__
        # Add proper initialization to MixerModel
        self._initialize_mixer_weights()
        
        # Log model architecture
        self._log_model_architecture()
        
        # Skip architecture testing for efficiency (can be enabled with TEST_MODEL_ARCH=1)

        # Debug toggle
        self._printed_once = False

    def _initialize_mixer_weights(self):
        """Initialize MixerModel weights with proper scaling"""
        def init_mixer_module(module):
            if isinstance(module, nn.Linear):
                # Use standard initialization scale for better gradient flow
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
                if hasattr(module, 'weight') and module.weight is not None:
                    nn.init.ones_(module.weight)
                if hasattr(module, 'bias') and module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        self.mixer.apply(init_mixer_module)
        logger.info(f"[MODEL] Applied standard initialization (gain=1.0) to MixerModel components")


    def _log_model_architecture(self):
        """Log detailed model architecture information"""
        total_params = sum(p.numel() for p in self.parameters())
        mixer_params = sum(p.numel() for p in self.mixer.parameters())
        encoder_params = sum(p.numel() for p in self.input_encoder.parameters())
        mlp_params = sum(p.numel() for p in self.block.parameters())
        
        logger.info(f"[MODEL] Architecture Summary:")
        logger.info(f"[MODEL]   Total parameters: {total_params:,}")
        logger.info(f"[MODEL]   Encoder parameters: {encoder_params:,} ({100*encoder_params/total_params:.1f}%)")
        logger.info(f"[MODEL]   Mixer parameters: {mixer_params:,} ({100*mixer_params/total_params:.1f}%)")
        logger.info(f"[MODEL]   MLP parameters: {mlp_params:,} ({100*mlp_params/total_params:.1f}%)")
        logger.info(f"[MODEL]   Input: {self.num_qubits} qubits -> d_state={self.d_state} -> sequence_tokens={self.num_gates}")
        logger.info(f"[MODEL]   Sequence: {self.mamba_layers}x {self.ssm_layer} layers")
        logger.info(f"[MODEL]   Output: {self.num_gates} gates x 4 parameters each")
    
    def _should_test_architecture(self) -> bool:
        """Determine if we should run architecture tests"""
        return DEBUG_EVERY_FORWARD or os.getenv("TEST_MODEL_ARCH", "0") == "1"
    
    def _test_model_architecture(self):
        """Test model architecture with dummy inputs"""
        logger.info("[MODEL] Running architecture test with dummy input...")
        
        try:
            with torch.no_grad():
                # Create dummy input matching expected unitary dimensions
                expected_d_state = 2 ** (2 * self.num_qubits) * 2
                dummy_input = torch.randn(2, expected_d_state)

                if dummy_input.shape[1] != self.d_state:
                    logger.warning(f"[MODEL] Test: dummy d_state {dummy_input.shape[1]} != model.d_state {self.d_state}")

                # Test forward pass
                output = self.forward(dummy_input)
                
                # Validate output shape
                expected_output_shape = (2, self.num_gates * 4)
                if output.shape != expected_output_shape:
                    logger.error(f"[MODEL] Output shape mismatch: got {output.shape}, expected {expected_output_shape}")
                else:
                    logger.info(f"[MODEL] Architecture test passed: {dummy_input.shape} -> {output.shape}")
                
                # Validate output ranges
                validation = self.validator.validate_gate_parameters(output, self.num_qubits)
                logger.debug(f"[MODEL] Test output validation: {validation}")
                
        except Exception as e:
            logger.error(f"[MODEL] Architecture test failed: {e}")
            raise

    def _maybe_log(self, msg: str) -> None:
        if DEBUG_EVERY_FORWARD or not self._printed_once:
            logger.info(msg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with comprehensive debugging and validation"""
        self.debug_tracker.increment_forward()
        B = x.size(0)
        
        # Minimal input validation (only during first few forwards)
        if not hasattr(self, '_validation_done'):
            self._maybe_log(f"[MODEL] input: {tuple(x.shape)}")
            if not self.validator.validate_unitary_input(x[0], self.num_qubits):
                logger.warning("[MODEL] Input validation failed - continuing anyway")
            self._validation_done = True

        # Enhanced input processing
        try:
            # Debug raw input - check all inputs, not just high std
            raw_input_std = x.std().item()
            if not hasattr(self, '_input_logged'):
                logger.warning(f"[MODEL] RAW INPUT std: {raw_input_std:.3f}")
                logger.warning(f"[MODEL] Raw input stats: min={x.min():.3f}, max={x.max():.3f}, mean={x.mean():.3f}")
                self._input_logged = True
                
                # CRITICAL: Stop training if input is all zeros (but allow small random values for testing)
                if raw_input_std < 1e-8 and x.abs().max().item() < 1e-8:
                    logger.error(f"[MODEL] FATAL: Input data is all zeros! Dataset corruption detected.")
                    logger.error(f"[MODEL] This indicates dataset/model dimension mismatch.")
                    logger.error(f"[MODEL] Expected d_state=32 for 2-qubit, check dataset generation.")
                    raise RuntimeError("Zero input data detected - dataset regeneration required")
            
            x = self.input_encoder(x)
            
            # Remove excessive normalization - let the model's built-in norms handle it
            
            # Debug encoded output - always log first time
            encoded_std = x.std().item()
            if not hasattr(self, '_encoded_logged'):
                logger.warning(f"[MODEL] ENCODED OUTPUT std: {encoded_std:.3f}")
                logger.warning(f"[MODEL] Encoded stats: min={x.min():.3f}, max={x.max():.3f}, mean={x.mean():.3f}")
                self._encoded_logged = True
            
            self._maybe_log(f"[MODEL] after encoder: {tuple(x.shape)} -> expect [B, {self.num_gates*self.d_model}]")
            self.debug_tracker.log_layer_output("model_encoded", x)
        except Exception as e:
            logger.error(f"[MODEL] Input encoding failed: {e}")
            raise

        # Reshape to sequence format
        try:
            x = x.view(B, self.num_gates, self.d_model)
            self._maybe_log(f"[MODEL] as seq: {tuple(x.shape)} (L={self.num_gates}, D={self.d_model})")
            self.debug_tracker.log_layer_output("model_reshaped", x)
        except Exception as e:
            logger.error(f"[MODEL] Reshaping failed: {e}")
            raise

        # MixerModel processing
        try:
            # Debug input to mixer - always log first time
            mixer_input_std = x.std().item()
            if not hasattr(self, '_mixer_input_logged'):
                logger.warning(f"[MODEL] MIXER INPUT std: {mixer_input_std:.3f}")
                logger.warning(f"[MODEL] Mixer input stats: min={x.min():.3f}, max={x.max():.3f}, mean={x.mean():.3f}")
                self._mixer_input_logged = True
            
            x = self.mixer(hidden_states=x)
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)  # Clean mixer output
            self._maybe_log(f"[MODEL] after MixerModel ({self.ssm_layer}, {self.mamba_layers} layers): {tuple(x.shape)}")
            self.debug_tracker.log_layer_output("model_mixed", x)
        except Exception as e:
            logger.error(f"[MODEL] MixerModel processing failed: {e}")
            raise

        # Post-processing
        try:
            x = self.mixer_dropout(x)  # Add dropout after MixerModel
            self._maybe_log(f"[MODEL] after mixer dropout: {tuple(x.shape)}")
            self.debug_tracker.log_layer_output("model_post_dropout", x)

            x = self.block(x)
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)  # Clean after ResidualFFN
            x = self.final_norm(x)  # Add final normalization for stability
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)  # Clean after normalization
            self._maybe_log(f"[MODEL] after ResidualFFN + final norm: {tuple(x.shape)}")
            self.debug_tracker.log_layer_output("model_post_ffn", x)
        except Exception as e:
            logger.error(f"[MODEL] Post-processing failed: {e}")
            raise

        # Generate gate parameters
        try:
            raw = self.fc_out(x)  # [B, L, 4]
            raw = torch.nan_to_num(raw, nan=0.0, posinf=1e4, neginf=-1e4)  # Clean raw output from fc_out
            self._maybe_log(f"[MODEL] after fc_out (raw): {tuple(raw.shape)}")
            self.debug_tracker.log_layer_output("model_raw_output", raw)

            # Apply parameter constraints (simplified to avoid gradient saturation)
            angle = torch.tanh(raw[..., 2])  # Keep angles in [-1, 1] - this is necessary
            angle = torch.nan_to_num(angle, nan=0.0, posinf=1.0, neginf=-1.0)  # Clean angle NaNs immediately
            
            # Simplified constraints - let training loss handle valid ranges
            gate_type = raw[..., 0]  # No sigmoid constraint - let model learn valid range
            qubit = raw[..., 1]      # No sigmoid constraint - let model learn valid range  
            target = raw[..., 3]     # No tanh constraint - let model learn valid range
            
            # Clean raw outputs to prevent NaN propagation
            gate_type = torch.nan_to_num(gate_type, nan=0.0, posinf=1e4, neginf=-1e4)
            qubit = torch.nan_to_num(qubit, nan=0.0, posinf=1e4, neginf=-1e4)
            target = torch.nan_to_num(target, nan=0.0, posinf=1e4, neginf=-1e4)

            out = torch.stack([gate_type, qubit, angle, target], dim=-1)  # [B, L, 4]
            self._maybe_log(f"[MODEL] stacked: {tuple(out.shape)}")
            self.debug_tracker.log_layer_output("model_constrained", out)

            # Clean NaN/Inf values to prevent model instability
            out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
            
            # Flatten for compatibility with training pipeline
            out = out.reshape(B, self.num_gates * 4)
            self._maybe_log(f"[MODEL] final: {tuple(out.shape)}; L={out.size(1)//4}")
            
            # Final validation
            validation = self.validator.validate_gate_parameters(out, self.num_qubits)
            if self.debug_tracker.forward_count <= 3:
                logger.debug(f"[MODEL] Output validation: {validation}")
                
        except Exception as e:
            logger.error(f"[MODEL] Output generation failed: {e}")
            raise

        self._printed_once = True
        return out

    def compute_weighted_loss(self, predictions: torch.Tensor, targets: torch.Tensor, 
                             mask: torch.Tensor, loss_fn: WeightedQuantumLoss) -> torch.Tensor:
        """Compute weighted loss with validation"""
        try:
            return loss_fn(predictions, targets, mask)
        except Exception as e:
            logger.error(f"[MODEL] Loss computation failed: {e}")
            raise

    def run_diagnostic(self) -> Dict[str, Any]:
        """Run comprehensive model diagnostics"""
        diagnostics = {
            "model_info": self.get_model_info(),
            "parameter_health": {},
            "gradient_health": {},
            "architecture_test": None
        }
        
        # Check parameter health
        for name, param in self.named_parameters():
            health = ModelValidator.check_tensor_health(param, name)
            if health["has_nan"] or health["has_inf"]:
                diagnostics["parameter_health"][name] = health
        
        # Check gradient health (if available)
        for name, param in self.named_parameters():
            if param.grad is not None:
                grad_health = ModelValidator.check_tensor_health(param.grad, f"{name}_grad")
                if grad_health["has_nan"] or grad_health["has_inf"] or abs(grad_health["mean"]) > 10:
                    diagnostics["gradient_health"][name] = grad_health
        
        # Architecture test
        try:
            self._test_model_architecture()
            diagnostics["architecture_test"] = "PASSED"
        except Exception as e:
            diagnostics["architecture_test"] = f"FAILED: {e}"
        
        return diagnostics

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        """Allocate inference cache for efficient generation"""
        logger.debug(f"[MODEL] Allocating inference cache: batch_size={batch_size}, max_seqlen={max_seqlen}")
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

    def get_model_info(self) -> dict:
        """Return comprehensive model information"""
        total_params = sum(p.numel() for p in self.parameters())
        mixer_params = sum(p.numel() for p in self.mixer.parameters())
        encoder_params = sum(p.numel() for p in self.input_encoder.parameters())
        mlp_params = sum(p.numel() for p in self.block.parameters())
        
        return {
            "total_parameters": total_params,
            "mixer_parameters": mixer_params,
            "encoder_parameters": encoder_params,
            "mlp_parameters": mlp_params,
            "mamba_layers": self.mamba_layers,
            "d_model": self.d_model,
            "num_gates": self.num_gates,
            "num_qubits": self.num_qubits,
            "architecture": f"Enhanced MixerModel ({self.ssm_layer})",
            "ssm_layer": self.ssm_layer,
            "enhanced_encoder": isinstance(self.input_encoder, EnhancedUnitaryEncoder),
            "complexity": "O(n) linear scaling",
            "debug_enabled": self.debug_tracker.enabled,
        }


# ------------------------ LR Scheduler ------------------------ #
class WarmupCosine:
    """Linear warmup + cosine decay LR schedule with validation"""
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int, total_epochs: int, base_lr: float) -> None:
        assert warmup_epochs >= 0, f"warmup_epochs must be non-negative, got {warmup_epochs}"
        assert total_epochs > warmup_epochs, f"total_epochs must be > warmup_epochs, got {total_epochs} vs {warmup_epochs}"
        assert base_lr > 0, f"base_lr must be positive, got {base_lr}"
        
        self.opt = optimizer
        self.warm = max(1, int(warmup_epochs))
        self.total = max(self.warm + 1, int(total_epochs))
        self.base = float(base_lr)
        
        logger.info(f"[LR] Scheduler: warmup={self.warm}, total={self.total}, base_lr={self.base:.6f}")

    def step(self, epoch: int) -> None:
        if epoch < self.warm:
            lr = self.base * float(epoch + 1) / float(self.warm)
        else:
            # Less aggressive cosine decay - maintain higher minimum LR
            t = (epoch - self.warm) / max(1, (self.total - self.warm))
            # Instead of dropping to 0, maintain 20% of base_lr as minimum
            lr = max(0.2 * self.base, 0.5 * self.base * (1.0 + math.cos(math.pi * t)))
        
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        
        if epoch < 5 or epoch % 20 == 0:
            logger.debug(f"[LR] epoch={epoch} lr={lr:.6e}")


# ------------------------ Factory Functions & Tests ------------------------ #
def create_enhanced_quantum_model(d_state: int, train_gates: int, **kwargs) -> QuantumCircuitModel:
    """
    Factory function to create enhanced quantum circuit model with validation
    """
    # Validate core parameters
    assert d_state > 0, f"d_state must be positive, got {d_state}"
    assert train_gates > 0, f"train_gates must be positive, got {train_gates}"
    
    default_kwargs = {
        'num_qubits': 2,  # Set to 2 qubits for this model
        'mamba_d_model': 512,  # GPU-optimized: powers of 2 are efficient
        'mamba_d_state': 64,   # Increased for better representation capacity
        'mamba_layers': 2,     # Restored to 2 layers for better learning
        'd_conv': 4,
        'expand': 2,
        'p_drop': 0.1,  # Reduced dropout since we have better regularization now
        'ssm_layer': 'Mamba1',
        'd_intermediate': 1024,  # Explicit value: d_model * 2 for efficiency
        'attn_layer_idx': None,
        'rms_norm': True,       # RMSNorm is faster than LayerNorm
        'fused_add_norm': True,  # Updated to use optimizations
        'residual_in_fp32': True,  # Updated to use optimizations
        # Enhanced features - can be disabled for simpler training
        'use_enhanced_encoder': False,  # Simplified for better convergence
        'encoder_dropout': 0.2,
        'enable_unitarity_loss': False,
        'unitarity_weight': 0.01,
    }
    default_kwargs.update(kwargs)
    
    # Validate final parameters
    num_qubits = default_kwargs['num_qubits']
    expected_d_state = 2 ** (2 * num_qubits) * 2
    if d_state != expected_d_state:
        logger.warning(f"[FACTORY] d_state={d_state} doesn't match expected={expected_d_state} for {num_qubits} qubits")
    
    model = QuantumCircuitModel(
        d_state=d_state,
        train_gates=train_gates,
        **default_kwargs
    )
    
    # Log creation success
    info = model.get_model_info()
    logger.info(f"[FACTORY] Created Enhanced Quantum Circuit Model:")
    logger.info(f"[FACTORY]   Architecture: {info['architecture']}")
    logger.info(f"[FACTORY]   Enhanced Encoder: {info['enhanced_encoder']}")
    logger.info(f"[FACTORY]   Debug Enabled: {info['debug_enabled']}")
    
    return model


def test_model_components():
    """Test individual model components"""
    logger.info("[TEST] Running component tests...")
    
    # Test enhanced encoder
    try:
        encoder = EnhancedUnitaryEncoder(d_state=1024, output_dim=2048)
        test_input = torch.randn(4, 1024)
        output = encoder(test_input)
        assert output.shape == (4, 2048), f"Encoder output shape mismatch: {output.shape}"
        logger.info("[TEST] Enhanced encoder: PASSED")
    except Exception as e:
        logger.error(f"[TEST] Enhanced encoder: FAILED - {e}")
    
    # Test weighted loss
    try:
        loss_fn = WeightedQuantumLoss()
        pred = torch.randn(2, 120)  # 30 gates * 4 params
        target = torch.randn(2, 120)
        mask = torch.ones(2, 120)
        loss = loss_fn(pred, target, mask)
        assert loss.item() >= 0, f"Loss should be non-negative: {loss.item()}"
        logger.info("[TEST] Weighted loss: PASSED")
    except Exception as e:
        logger.error(f"[TEST] Weighted loss: FAILED - {e}")
    
    logger.info("[TEST] Component tests completed")


__all__ = [
    "ModelValidator",
    "DebugTracker",
    "EnhancedUnitaryEncoder",
    "WeightedQuantumLoss", 
    "ResidualFFN",
    "QuantumCircuitModel",
    "WarmupCosine", 
    "create_enhanced_quantum_model",
    "test_model_components",
    "MixerModel",
    "GradScaler",
    "autocast",
    "AMP_DTYPE",
    "MAX_GATES",
]
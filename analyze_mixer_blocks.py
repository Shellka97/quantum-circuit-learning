import torch
import sys
import os

# Add the project directory to Python path
sys.path.append('/home/khen_proj_1/quantum_mamba_project/LabelsQuantumCirc')

from Model import QuantumCircuitModel, MixerModel, create_block

def analyze_mixer_block_architecture():
    """Analyze the internal structure of mixer blocks"""
    
    print("=== Mixer Block Internal Architecture ===\n")
    
    # Model configuration
    d_model = 256
    num_qubits = 4
    num_gates = 10
    
    # Create the model to get actual block structure
    model = QuantumCircuitModel(d_model=d_model, num_qubits=num_qubits, num_gates=num_gates)
    backbone = model.backbone
    
    print(f"MixerModel Configuration:")
    print(f"  - d_model: {d_model}")
    print(f"  - n_layer: 2")
    print(f"  - d_intermediate: 0 (no MLP)")
    print(f"  - SSM layer: Mamba1")
    print(f"  - No attention layers")
    print(f"  - RMSNorm: False (using LayerNorm)")
    print(f"  - fused_add_norm: True")
    print()
    
    # Analyze each layer
    for layer_idx, layer in enumerate(backbone.layers):
        print(f"Layer {layer_idx}:")
        print("-" * 30)
        
        # Block structure
        print(f"Block type: {type(layer).__name__}")
        print(f"Layer index: {layer.layer_idx}")
        
        # Analyze mixer (Mamba block)
        mixer = layer.mixer
        print(f"\nMixer (Mamba1):")
        print(f"  Type: {type(mixer).__name__}")
        print(f"  d_model: {mixer.d_model}")
        print(f"  d_state: {mixer.d_state}")
        print(f"  d_conv: {mixer.d_conv}")
        print(f"  expand: {mixer.expand}")
        print(f"  d_inner: {mixer.d_inner}")
        print(f"  dt_rank: {mixer.dt_rank}")
        print(f"  use_fast_path: {mixer.use_fast_path}")
        
        # Count mixer parameters
        mixer_params = sum(p.numel() for p in mixer.parameters())
        print(f"  Parameters: {mixer_params:,}")
        
        # Analyze mixer components
        print(f"\n  Mamba Components:")
        for name, module in mixer.named_children():
            if hasattr(module, 'weight'):
                if len(module.weight.shape) == 2:
                    params = module.weight.numel() + (module.bias.numel() if module.bias is not None else 0)
                    print(f"    {name}: {module.weight.shape} ({params:,} params)")
                else:
                    params = module.weight.numel()
                    print(f"    {name}: {module.weight.shape} ({params:,} params)")
            else:
                print(f"    {name}: {type(module).__name__}")
        
        # Analyze Block components
        print(f"\nBlock Components:")
        for name, module in layer.named_children():
            params = sum(p.numel() for p in module.parameters())
            print(f"  {name}: {type(module).__name__} ({params:,} params)")
            
            # Detail for norm layers
            if 'norm' in name.lower() and hasattr(module, 'weight'):
                print(f"    Shape: {module.weight.shape}")
        
        # Check if layer has norm and mlp attributes directly
        if hasattr(layer, 'norm'):
            norm = layer.norm
            norm_params = sum(p.numel() for p in norm.parameters())
            print(f"\nNorm layer: {type(norm).__name__} ({norm_params} params)")
        
        if hasattr(layer, 'mlp') and layer.mlp is not None:
            mlp = layer.mlp
            mlp_params = sum(p.numel() for p in mlp.parameters())
            print(f"MLP: {type(mlp).__name__} ({mlp_params} params)")
        else:
            print(f"MLP: None (disabled, d_intermediate=0)")
        
        # Total layer parameters
        layer_params = sum(p.numel() for p in layer.parameters())
        print(f"\nTotal Layer {layer_idx} parameters: {layer_params:,}")
        print("=" * 50)
    
    # Final norm layer
    norm_f = backbone.norm_f
    norm_f_params = sum(p.numel() for p in norm_f.parameters())
    print(f"\nFinal Norm Layer:")
    print(f"  Type: {type(norm_f).__name__}")
    print(f"  Parameters: {norm_f_params:,}")
    
    # Total backbone parameters
    total_backbone_params = sum(p.numel() for p in backbone.parameters())
    print(f"\nTotal Backbone Parameters: {total_backbone_params:,}")
    
    return backbone

def detailed_mamba_structure():
    """Show detailed Mamba block internal structure"""
    print("\n=== Detailed Mamba1 Block Structure ===\n")
    
    d_model = 256
    
    # Create a single Mamba block to examine
    from mamba_ssm.modules.mamba_simple import Mamba
    mamba_block = Mamba(d_model=d_model)
    
    print("Mamba1 Internal Components:")
    print("-" * 40)
    
    for name, param in mamba_block.named_parameters():
        print(f"{name:<20}: {str(param.shape):<15} ({param.numel():>8,} params)")
    
    print(f"\nMamba1 Key Dimensions:")
    print(f"  d_model: {mamba_block.d_model}")
    print(f"  d_state: {mamba_block.d_state}")
    print(f"  d_conv: {mamba_block.d_conv}")
    print(f"  expand: {mamba_block.expand}")
    print(f"  d_inner: {mamba_block.d_inner}")
    print(f"  dt_rank: {mamba_block.dt_rank}")
    
    total_mamba_params = sum(p.numel() for p in mamba_block.parameters())
    print(f"\nTotal Mamba1 Parameters: {total_mamba_params:,}")

if __name__ == "__main__":
    try:
        backbone = analyze_mixer_block_architecture()
        detailed_mamba_structure()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
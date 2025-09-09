# overfitting_fixes.py
"""
Configuration overrides based on latest training logs (September 8, 2025)

Latest Training Issues:
- Training stopped at epoch 72 with early stopping no_improve=8/8 (too early)
- Best validation loss at epoch 64 (2.234441)  
- Best fidelity at epoch 43 (1.000000), then dropped to 0.200000
- Severe overfitting: train loss decreased while val loss increased
- Gradient norm issues: many "inf" values indicating instability

Key fixes applied:
1. INCREASED early stopping patience from 8 to 25 epochs (was stopping too early)
2. REDUCED base learning rate from 1e-3 to 3e-4 (gradient instability)
3. IMPROVED LR scheduling: plateau-based instead of cosine restarts
4. INCREASED max epochs from 75 to 150 with better early stopping
5. ADDED gradient accumulation for training stability
"""

import torch

# Overfitting fix configuration
OVERFITTING_FIX_CONFIG = {
    # Early stopping - FIXED based on Sep 8 log analysis (stopped too early at 8/8)
    'early_stopping_patience': 25,  # INCREASED: Training stopped too early, best fidelity was at epoch 43
    'early_stopping_min_delta': 5e-5,  # INCREASED: More sensitive to real improvements  
    'early_stopping_restore_best': True,  # CRITICAL: Restore best weights from epoch 43
    
    # Model regularization - ANTI-OVERFITTING focused (from original p_drop: 0.05)
    'dropout_rate': 0.15,  # INCREASED from 0.05 to 0.15 to combat overfitting
    'encoder_dropout': 0.15,  # INCREASED from 0.05 to 0.15 in encoder
    'weight_decay': 1e-2,  # MATCHED to original training config (0.01)
    
    # Learning rate schedule fixes - FIXED based on gradient norm issues (many "inf")
    'warmup_epochs': 5,  # INCREASED: More warmup for gradient stability
    'base_lr': 3e-4,  # REDUCED: From 1e-3 to prevent gradient instability 
    'lr_schedule': 'plateau',  # SIMPLE: ReduceLROnPlateau for adaptive reduction
    'lr_patience': 8,  # Reduce LR after 8 epochs without val improvement
    'lr_factor': 0.7,  # Keep 30% reduction
    'min_lr': 3e-5,  # INCREASED: Don't let LR get too low (was 5e-7)
    
    # Model architecture - CORRECTED to match actual training config
    'mamba_layers': 2,  # CORRECTED: From actual training config (train_BACKUP shows 2)
    'mamba_d_model': 512,  # CORRECTED: From actual training config (train_BACKUP shows 512)  
    'mamba_d_state': 64,  # CORRECTED: From actual training config (train_BACKUP shows 64)
    
    # Training stability - OPTIMIZED based on memory analysis (Sep 9, 2025)
    'gradient_clip_norm': 0.5,  # KEEP: Gradient clipping is working (prevented more "inf" norms)
    'batch_size': 256,  # REDUCED: From 512 to 256 due to CUDA OOM errors in logs
    'max_epochs': 150,  # INCREASED: Allow more epochs with better early stopping
    'gradient_accumulation_steps': 4,  # INCREASED: From 2 to 4 to maintain effective batch size (256*4=1024)
    'memory_cleanup_frequency': 10,  # NEW: Clean up CUDA memory every 10 batches
    
    # Validation and performance - OPTIMIZED
    'validate_every': 2,  # OPTIMIZED: Every 2 epochs to save time
    'save_best_only': True,  # Only save when validation improves
    'mixed_precision': True,  # OPTIMIZED: Enable FP16 for speed
    'compile_model': True,  # OPTIMIZED: Use torch.compile for speed
    
    # Additional anti-overfitting techniques
    'label_smoothing': 0.1,  # Label smoothing to reduce overconfidence
    'data_augmentation': True,  # Enable data augmentation if available
    'ema_decay': 0.999,  # Exponential moving average for model weights
}

def create_regularized_optimizer(model_parameters, config=None):
    """Create optimizer with weight decay for regularization"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
        
    return torch.optim.AdamW(
        model_parameters, 
        lr=config['base_lr'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999),
        eps=1e-8
    )

def create_lr_scheduler(optimizer, config=None):
    """Create learning rate scheduler based on config setting"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
    
    lr_schedule = config.get('lr_schedule', 'plateau')
    
    if lr_schedule == 'plateau':
        # Use ReduceLROnPlateau for adaptive LR reduction
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',  # Minimize validation loss
            factor=config['lr_factor'],  # 0.7
            patience=config['lr_patience'],  # 8 epochs
            cooldown=3,  # Wait 3 epochs after reduction  
            min_lr=config['min_lr'],  # 3e-5
            verbose=True  # Print LR changes
        )
    elif lr_schedule == 'cosine_with_restarts':
        # Original cosine annealing with restarts
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config['warmup_epochs'],  # Initial restart period
            T_mult=2,  # Period multiplication factor
            eta_min=config['min_lr'],
            last_epoch=-1
        )
    else:
        raise ValueError(f"Unknown lr_schedule: {lr_schedule}")

def create_early_stopping_callback(config=None):
    """Create early stopping configuration"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
        
    return {
        'patience': config['early_stopping_patience'],
        'min_delta': config['early_stopping_min_delta'], 
        'restore_best_weights': config['early_stopping_restore_best'],
        'mode': 'min',  # Monitor validation loss (minimize)
        'verbose': True
    }

def create_mixed_precision_scaler(config=None):
    """Create GradScaler for mixed precision training"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
    
    if config.get('mixed_precision', False):
        return torch.amp.GradScaler('cuda')  # Updated: Fixed deprecated function
    return None

def compile_model_if_enabled(model, config=None):
    """Compile model with torch.compile if enabled"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
        
    if config.get('compile_model', False):
        try:
            return torch.compile(model, mode='reduce-overhead')
        except Exception as e:
            print(f"Warning: torch.compile failed, using uncompiled model: {e}")
            return model
    return model

def get_autocast_context(config=None):
    """Get autocast context for mixed precision"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
        
    if config.get('mixed_precision', False):
        return torch.amp.autocast('cuda')  # Updated: Fixed deprecated function
    else:
        from contextlib import nullcontext
        return nullcontext()

def create_ema_model(model, decay=None, config=None):
    """Create Exponential Moving Average model for better generalization"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
    if decay is None:
        decay = config.get('ema_decay', 0.999)
        
    try:
        from torch_ema import ExponentialMovingAverage
        return ExponentialMovingAverage(model.parameters(), decay=decay)
    except ImportError:
        print("Warning: torch_ema not available, skipping EMA")
        return None

def apply_label_smoothing(targets, num_classes, smoothing=None, config=None):
    """Apply label smoothing to reduce overconfidence"""
    if config is None:
        config = OVERFITTING_FIX_CONFIG
    if smoothing is None:
        smoothing = config.get('label_smoothing', 0.0)
    
    if smoothing <= 0.0:
        return targets
        
    # Create smoothed labels
    confidence = 1.0 - smoothing
    smooth_value = smoothing / (num_classes - 1)
    
    # Convert targets to one-hot if needed
    if targets.dim() == 1:
        targets_one_hot = torch.zeros(targets.size(0), num_classes, device=targets.device)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), confidence)
        targets_one_hot += smooth_value
        return targets_one_hot
    
    return targets

def cleanup_cuda_memory(force_gc=False):
    """Clean up CUDA memory to prevent OOM errors"""
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            if force_gc:
                import gc
                gc.collect()
                # Only synchronize if we have an active CUDA context
                if torch.cuda.current_device() is not None:
                    torch.cuda.synchronize()
        except RuntimeError as e:
            # Handle cases where CUDA context isn't properly initialized
            if "out of memory" not in str(e).lower():
                import gc
                gc.collect()  # At least do CPU garbage collection

def check_memory_usage():
    """Check current CUDA memory usage and return usage statistics"""
    if torch.cuda.is_available():
        try:
            # Use the current device instead of assuming device 0
            device_id = torch.cuda.current_device() if torch.cuda._is_in_bad_fork() is False else 0
            allocated = torch.cuda.memory_allocated(device_id) / (1024**3)  # GB
            cached = torch.cuda.memory_reserved(device_id) / (1024**3)  # GB
            total = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)  # GB
            return {
                'allocated_gb': allocated,
                'cached_gb': cached,
                'total_gb': total,
                'free_gb': total - cached,
                'utilization': cached / total * 100
            }
        except (RuntimeError, AttributeError):
            # Fallback for when CUDA context isn't initialized
            try:
                total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                return {
                    'allocated_gb': 0.0,
                    'cached_gb': 0.0,
                    'total_gb': total,
                    'free_gb': total,
                    'utilization': 0.0
                }
            except:
                return None
    return None

def adaptive_batch_size(base_batch_size=256, memory_threshold=0.85):
    """Adaptively reduce batch size if memory utilization is too high"""
    mem_stats = check_memory_usage()
    if mem_stats and mem_stats['utilization'] > memory_threshold * 100:
        # Reduce batch size by half if memory usage is too high
        return max(base_batch_size // 2, 64)  # Minimum batch size of 64
    return base_batch_size

def print_overfitting_fixes():
    """Print summary of applied fixes"""
    print("=" * 65)
    print("CHECKPOINT-COMPATIBLE ANTI-OVERFITTING CONFIG APPLIED")
    print("=" * 65)
    print("🔄 CHECKPOINT COMPATIBILITY:")
    print(f"✓ Model dimensions UNCHANGED: layers={OVERFITTING_FIX_CONFIG['mamba_layers']}, d_model={OVERFITTING_FIX_CONFIG['mamba_d_model']}")
    print(f"✓ Can resume from existing checkpoints")
    print()
    print("🛡️ ANTI-OVERFITTING MEASURES:")
    print(f"✓ Dropout rate: INCREASED to {OVERFITTING_FIX_CONFIG['dropout_rate']} (stronger regularization)")
    print(f"✓ Weight decay: {OVERFITTING_FIX_CONFIG['weight_decay']} (L2 regularization)")
    print(f"✓ Early stopping patience: {OVERFITTING_FIX_CONFIG['early_stopping_patience']} epochs")
    print(f"✓ Label smoothing: {OVERFITTING_FIX_CONFIG['label_smoothing']} (reduces overconfidence)")
    print(f"✓ EMA decay: {OVERFITTING_FIX_CONFIG['ema_decay']} (model weight averaging)")
    print()
    print("⚡ PERFORMANCE OPTIMIZATIONS:")
    print(f"✓ Batch size: optimized to {OVERFITTING_FIX_CONFIG['batch_size']} (with {OVERFITTING_FIX_CONFIG['gradient_accumulation_steps']}x accumulation)")
    print(f"✓ Learning rate: {OVERFITTING_FIX_CONFIG['base_lr']} with {OVERFITTING_FIX_CONFIG['lr_schedule']} schedule")
    print(f"✓ Mixed precision: {OVERFITTING_FIX_CONFIG['mixed_precision']}")
    print(f"✓ Model compilation: {OVERFITTING_FIX_CONFIG['compile_model']}")
    print(f"✓ Max epochs: {OVERFITTING_FIX_CONFIG['max_epochs']}")
    print("=" * 65)

if __name__ == "__main__":
    print_overfitting_fixes()
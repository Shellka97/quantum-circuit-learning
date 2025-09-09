# optimized_config.py
"""
Optimized Training Configuration for 2Q Split Training
Based on analysis of training logs - fixes key issues without changing model dimensions
"""

OPTIMIZED_TRAINING_CONFIG = {
    # Fix #1: Better Learning Rate Schedule
    "base_lr": 3e-4,  # Increased from 5e-5 - more aggressive learning
    "min_lr_ratio": 0.1,  # Don't let LR drop below 10% of base (was dropping to near 0)
    "warmup_epochs": 5,  # Shorter warmup to start learning faster
    
    # Fix #2: Improved Early Stopping
    "early_stopping_patience": 20,  # Increased from 15 to allow more recovery time
    "early_stopping_min_delta": 1e-4,  # More sensitive to improvement
    "restore_best_weights": True,  # Restore best model when stopping
    
    # Fix #3: Better Gradient Handling  
    "gradient_clip_norm": 0.5,  # Reduced from undefined - prevent exploding gradients
    "gradient_accumulation_steps": 2,  # Accumulate gradients for larger effective batch
    
    # Fix #4: Adaptive Batch Size and Regularization
    "batch_size": 512,  # Larger batch for stable gradients
    "label_smoothing": 0.05,  # Light label smoothing to prevent overconfidence
    "weight_decay": 1e-3,  # Light weight decay for regularization
    
    # Fix #5: Learning Rate Recovery
    "lr_plateau_patience": 8,  # Reduce LR if no improvement for 8 epochs
    "lr_plateau_factor": 0.7,  # Reduce LR by 30% when plateaued
    "lr_plateau_cooldown": 3,  # Wait 3 epochs before another reduction
    
    # Fix #6: Data Augmentation & Regularization
    "mixup_alpha": 0.1,  # Light mixup for better generalization
    "cutmix_alpha": 0.0,  # No cutmix for structured data
    "ema_decay": 0.9999,  # Exponential moving average of model weights
    
    # Fix #7: Validation & Monitoring
    "validate_every": 1,  # Validate every epoch for better monitoring
    "log_every": 50,  # More frequent logging to catch issues early
    "save_best_only": True,  # Only save when model improves
    
    # Fix #8: Advanced Optimization
    "optimizer_type": "AdamW",  # Use AdamW for better weight decay handling
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,  # Slightly lower beta2 for better training dynamics
    "adam_eps": 1e-6,
    
    # Fix #9: Mixed Precision & Memory
    "mixed_precision": True,  # Use FP16 for faster training
    "compile_model": False,  # Disable torch.compile to avoid potential issues
    "pin_memory": True,  # Pin memory for faster data loading
    "num_workers": 4,  # Parallel data loading
    
    # Fix #10: Loss Function Improvements
    "loss_weights": {
        "gate_weight": 1.0,
        "qubit_weight": 1.0, 
        "angle_weight": 2.0,  # Give more weight to angle prediction
        "target_weight": 1.0
    },
    "huber_loss_delta": 0.1,  # Use Huber loss for angle prediction (more robust)
    
    # Training Schedule
    "max_epochs": 150,  # Allow more epochs with better early stopping
    "checkpoint_every": 10,  # Save intermediate checkpoints
}

AGGRESSIVE_RECOVERY_CONFIG = {
    """Configuration for when training is clearly stuck/overfitting"""
    "base_lr": 5e-4,  # Even higher learning rate
    "cosine_restarts": True,  # Use cosine restarts to "shake" the optimizer
    "restart_period": 15,  # Restart every 15 epochs
    "restart_mult": 1.2,  # Increase restart period by 20% each time
    "dropout_schedule": True,  # Start with high dropout, reduce over time
    "dropout_initial": 0.3,
    "dropout_final": 0.1,
    "curriculum_learning": True,  # Start with easier samples
}

def get_optimized_scheduler(optimizer, config=OPTIMIZED_TRAINING_CONFIG):
    """Create optimized learning rate scheduler with plateau detection"""
    import torch
    from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
    
    if config.get("cosine_restarts", False):
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config["restart_period"],
            T_mult=int(config["restart_mult"]),
            eta_min=config["base_lr"] * config["min_lr_ratio"]
        )
    else:
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config["lr_plateau_factor"],
            patience=config["lr_plateau_patience"],
            cooldown=config["lr_plateau_cooldown"],
            min_lr=config["base_lr"] * config["min_lr_ratio"],
            verbose=True
        )

def get_optimized_optimizer(model, config=OPTIMIZED_TRAINING_CONFIG):
    """Create optimized optimizer"""
    import torch
    
    return torch.optim.AdamW(
        model.parameters(),
        lr=config["base_lr"],
        weight_decay=config["weight_decay"],
        betas=(config["adam_beta1"], config["adam_beta2"]),
        eps=config["adam_eps"]
    )

# Quick apply function
def apply_optimizations_to_training(model, train_loader, val_loader):
    """Quick function to apply all optimizations"""
    config = OPTIMIZED_TRAINING_CONFIG
    
    optimizer = get_optimized_optimizer(model, config)
    scheduler = get_optimized_scheduler(optimizer, config)
    
    # Enable mixed precision
    if config["mixed_precision"]:
        from torch.cuda.amp import GradScaler, autocast
        scaler = GradScaler()
    else:
        scaler = None
        
    print("🚀 Applied optimized training configuration!")
    print(f"📊 Base LR: {config['base_lr']:.1e}, Batch Size: {config['batch_size']}")
    print(f"⏱️ Max Epochs: {config['max_epochs']}, Early Stop Patience: {config['early_stopping_patience']}")
    print(f"🎯 Gradient Clip: {config['gradient_clip_norm']}, Weight Decay: {config['weight_decay']}")
    
    return optimizer, scheduler, scaler, config
# Quantum Circuit Learning with Mamba Models

A comprehensive quantum circuit learning project using Mamba/Mixer models for quantum gate sequence prediction and optimization.

## Project Overview

This project implements quantum circuit learning using state-of-the-art sequence modeling techniques. It supports training models to predict quantum gate sequences for 2, 3, 4, and 5-qubit quantum systems using Mamba1/Mamba2 architectures.

## Key Features

- **Multi-Qubit Support**: Training configurations for 2Q, 3Q, 4Q, and 5Q quantum systems
- **Advanced Architecture**: Mamba1/Mamba2 with MixerModel integration
- **Robust Training**: Anti-overfitting measures and comprehensive validation
- **NaN-Safe Operations**: Advanced numerical stability and error handling
- **Comprehensive Monitoring**: Detailed logging, plotting, and circuit visualization
- **GPU Optimization**: Memory management and multi-GPU support

## Project Structure

```
khen_proj_1/
├── runs/code/                 # Training implementations
│   ├── 2Qsplit/              # 2-qubit quantum circuit training
│   ├── 3Qsplit/              # 3-qubit quantum circuit training  
│   ├── 4Qsplit/              # 4-qubit quantum circuit training
│   ├── 5Qsplit/              # 5-qubit quantum circuit training
│   └── SRV_task/             # Service tasks and utilities
├── checkpoints/              # Model checkpoints
├── Checkpoints_quantum_circuits/ # Quantum-specific checkpoints
├── dataset_quantum_circuits/ # Generated datasets
├── plots_quantum_circuits/   # Training plots and visualizations
├── quantum_circuit_img/      # Circuit diagram images
├── comprehensive_datasets/   # Dataset archives
├── models/                   # Saved model files
├── logs/                     # Training logs
└── README.md                 # This file
```

## Core Components

### Training Scripts
- `train.py` - Main training entry point for each qubit configuration
- `Model_with_mixer.py` - Core model architecture with Mamba/Mixer integration
- `qutils.py` - Quantum circuit utilities and validation functions
- `dataset.py` - Dataset generation and management
- `overfitting_fixes.py` - Anti-overfitting measures and optimizations

### Key Models
- **QuantumCircuitModel**: Enhanced Mamba-based architecture for quantum circuits
- **MixerModel**: Production-ready mixer supporting Mamba1/Mamba2 and attention layers
- **WeightedQuantumLoss**: Specialized loss function for quantum gate learning

## Installation

1. **Prerequisites**:
   ```bash
   python >= 3.8
   PyTorch >= 1.12
   CUDA-capable GPU (recommended)
   ```

2. **Dependencies**:
   ```bash
   pip install torch torchvision torchaudio
   pip install qiskit  # For quantum circuit validation
   pip install matplotlib seaborn  # For plotting
   pip install numpy pandas  # Data processing
   ```

3. **Optional**: For enhanced performance
   ```bash
   pip install mamba-ssm  # Mamba state space models
   pip install triton     # Optimized kernels
   ```

## Usage

### Basic Training

Navigate to the desired qubit configuration and run training:

```bash
cd runs/code/3Qsplit
python train.py
```

### GPU Selection

Choose specific GPU(s) using environment variables:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py     # Use GPU 0
CUDA_VISIBLE_DEVICES=1,3 python train.py   # Use GPUs 1 and 3
```

### Configuration

Each training script includes comprehensive configuration options:

- **Model Architecture**: Mamba dimensions, layers, dropout
- **Training**: Batch size, learning rate, epochs, early stopping
- **Data**: Dataset size, validation splits, augmentation
- **Hardware**: GPU selection, memory management

## Advanced Features

### Anti-Overfitting Measures
- Mixed precision training (FP16)
- Gradient accumulation and clipping
- Advanced learning rate scheduling
- EMA (Exponential Moving Average) weights
- Label smoothing and regularization

### Numerical Stability
- Comprehensive NaN/Inf detection and cleaning
- Gradient health monitoring
- Memory usage tracking
- Automatic error recovery

### Quantum Circuit Features
- Circuit visualization and validation
- Unitary matrix reconstruction
- Gate fidelity calculations
- Phase-invariant error metrics

## Model Architecture

The core architecture combines:

1. **Input Encoder**: Projects unitary matrices to sequence space
2. **MixerModel**: Mamba1/Mamba2 layers for sequence modeling
3. **ResidualFFN**: Feed-forward processing with residual connections
4. **Output Decoder**: Generates quantum gate parameters (type, qubit, angle, target)

### Key Innovations
- **Enhanced Validation**: NaN-safe parameter validation
- **Robust Forward Pass**: Multi-stage NaN cleaning and error handling
- **Flexible Architecture**: Support for both Mamba1 and Mamba2
- **Quantum-Specific Loss**: Weighted loss functions for gate learning

## Monitoring and Debugging

### Training Monitoring
- Real-time loss tracking and validation metrics
- Gate fidelity and Frobenius norm calculations  
- Gradient norm monitoring and health checks
- Memory usage and performance profiling

### Visualization
- Training/validation loss plots
- Circuit diagram generation
- Best sample visualization
- Architecture test outputs

## Recent Improvements

### NaN Handling (Latest Update)
- **Problem**: Model instability causing NaN values in validation
- **Solution**: Comprehensive NaN cleaning throughout forward pass
- **Impact**: More robust training with clearer error messages
- **Status**: Applied to 2Qsplit and 3Qsplit, available for 4Q/5Q

## Contributing

This project follows quantum machine learning best practices:

1. **Code Quality**: Comprehensive error handling and validation
2. **Documentation**: Detailed logging and inline documentation
3. **Testing**: Architecture validation and self-tests
4. **Reproducibility**: Deterministic training with proper seeding

## Hardware Requirements

### Minimum
- CUDA-capable GPU with 8GB+ VRAM
- 16GB+ system RAM
- 50GB+ storage space

### Recommended  
- RTX 3080/4080 or equivalent (16GB+ VRAM)
- 32GB+ system RAM
- NVMe SSD storage
- Multiple GPUs for larger qubit systems

## License

[Add your license here]

## Citation

If you use this code in your research, please cite:

```
[Add citation information]
```

## Contact

[Add contact information]

---

**Note**: This project is under active development. Recent updates include enhanced numerical stability and NaN handling for more robust quantum circuit learning.
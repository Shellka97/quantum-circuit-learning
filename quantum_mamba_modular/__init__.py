"""
Quantum Mamba: Quantum Circuit Synthesis using Mamba Architecture

This module provides a Mamba-based neural network for synthesizing quantum circuits
from unitary matrices. The architecture follows the original Mamba design patterns
while being optimized for quantum circuit generation tasks.

Classes:
    QuantumMambaConfig: Configuration class for model parameters
    QuantumMixerModel: Core Mamba-based mixer model
    QuantumCircuitModel: Main model for quantum circuit synthesis
    
Functions:
    create_quantum_circuit_model: Convenience function for model creation
"""

from .config import QuantumMambaConfig
from .model import QuantumCircuitModel, QuantumMixerModel
from .utils import create_quantum_circuit_model

__version__ = "1.0.0"
__author__ = "Quantum Mamba Team"

__all__ = [
    "QuantumMambaConfig",
    "QuantumCircuitModel", 
    "QuantumMixerModel",
    "create_quantum_circuit_model",
]
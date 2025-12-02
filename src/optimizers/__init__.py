"""
Optimizer Registry and Factory Module

This module provides a centralized registry for all optimizers and a factory function
to instantiate them. This makes it easy to add new optimizers and manage them consistently.
"""

from typing import Dict, Type, List, Tuple
from torch.optim import Optimizer

from .base import BaseOptimizer
from src.config import OPTIMIZER_DEFAULTS, OPTIMIZER_DESCRIPTIONS, OPTIMIZER_STATUS, SPECIAL_OPTIMIZERS


# Registry mapping optimizer names to their classes
_OPTIMIZER_REGISTRY: Dict[str, Type[Optimizer]] = {}


def register_optimizer(name: str):
    """
    Decorator to register an optimizer class in the registry.
    
    Usage:
        @register_optimizer('MyOptimizer')
        class MyOptimizer(BaseOptimizer):
            ...
    
    Args:
        name (str): Name to register the optimizer under
    """
    def decorator(optimizer_class: Type[Optimizer]):
        _OPTIMIZER_REGISTRY[name] = optimizer_class
        return optimizer_class
    return decorator


def get_optimizer(name: str, model_params, **kwargs):
    """
    Factory function to create an optimizer instance.
    
    Args:
        name (str): Name of the optimizer (e.g., 'Adam', 'SGD', 'Ballistic')
        model_params: Model parameters to optimize
        **kwargs: Optimizer-specific hyperparameters (overrides defaults from config)
        
    Returns:
        optimizer: Instance of the requested optimizer
        
    Raises:
        ValueError: If the optimizer name is not registered
    """
    # Load optimizers lazily when actually needed
    _load_optimizers()
    
    if name not in _OPTIMIZER_REGISTRY:
        available = list_available_optimizers()
        raise ValueError(
            f"Optimizer '{name}' not found in registry. "
            f"Available optimizers: {available}"
        )
    
    # Get default hyperparameters and merge with user-provided kwargs
    defaults = OPTIMIZER_DEFAULTS.get(name, {}).copy()
    defaults.update(kwargs)
    
    # Instantiate the optimizer
    optimizer_class = _OPTIMIZER_REGISTRY[name]
    return optimizer_class(model_params, **defaults)


def list_available_optimizers() -> List[str]:
    """
    Get a list of all registered optimizer names.
    
    Returns:
        List of optimizer names
    """
    return list(_OPTIMIZER_REGISTRY.keys())


def list_implemented_optimizers() -> List[str]:
    """
    Get a list of implemented optimizers (status = 'implemented').
    
    Returns:
        List of implemented optimizer names
    """
    return [name for name in _OPTIMIZER_REGISTRY.keys() 
            if OPTIMIZER_STATUS.get(name) == 'implemented']


def get_optimizer_info(name: str) -> Dict:
    """
    Get information about an optimizer.
    
    Args:
        name (str): Optimizer name
        
    Returns:
        Dictionary with optimizer info (description, defaults, status, etc.)
    """
    if name not in _OPTIMIZER_REGISTRY:
        raise ValueError(f"Optimizer '{name}' not found")
    
    # For info queries, we don't need to load the actual classes
    # Only load if the class is actually None (not yet loaded)
    class_name = name + 'Optimizer'
    if _OPTIMIZER_REGISTRY[name] is not None:
        class_name = _OPTIMIZER_REGISTRY[name].__name__
    
    info = {
        'name': name,
        'class': class_name,
        'description': OPTIMIZER_DESCRIPTIONS.get(name, 'No description available'),
        'status': OPTIMIZER_STATUS.get(name, 'unknown'),
        'defaults': OPTIMIZER_DEFAULTS.get(name, {}),
        'special': SPECIAL_OPTIMIZERS.get(name, {}),
    }
    
    return info


def print_optimizer_info(name: str = None):
    """
    Pretty-print information about one or all optimizers.
    
    Args:
        name (str, optional): Specific optimizer name. If None, prints all.
    """
    if name:
        info = get_optimizer_info(name)
        print(f"\n{info['name']} ({info['status']})")
        print(f"  Class: {info['class']}")
        print(f"  Description: {info['description']}")
        print(f"  Defaults: {info['defaults']}")
        if info['special']:
            print(f"  Special requirements: {info['special']}")
    else:
        print("\nAvailable Optimizers:")
        print("=" * 80)
        for opt_name in sorted(_OPTIMIZER_REGISTRY.keys()):
            info = get_optimizer_info(opt_name)
            status_symbol = "✓" if info['status'] == 'implemented' else "○"
            print(f"  {status_symbol} {opt_name:20} - {info['description']}")
        print("=" * 80)


# Lazy loading flag
_OPTIMIZERS_LOADED = False


def _load_optimizers():
    """
    Lazy load optimizer implementations only when needed.
    This avoids loading torch and other heavy dependencies just to list optimizers.
    """
    global _OPTIMIZERS_LOADED
    if not _OPTIMIZERS_LOADED:
        # Import optimizer implementations to trigger registration
        from .sgd import SGDOptimizer, SGDMomentumOptimizer
        from .adam import AdamOptimizer
        from .adamw import AdamWOptimizer
        from .rmsprop import RMSpropOptimizer
        from .nadam import NadamOptimizer
        from .adagrad import AdaGradOptimizer
        from .ballistic import BallisticOptimizer
        from .lion import LionOptimizer
        from .muon import MuonOptimizer
        _OPTIMIZERS_LOADED = True


# Pre-register optimizer names without loading implementations
# This allows list_optimizers to work without loading torch
_OPTIMIZER_REGISTRY['SGD'] = None
_OPTIMIZER_REGISTRY['SGD_Momentum'] = None
_OPTIMIZER_REGISTRY['Adam'] = None
_OPTIMIZER_REGISTRY['AdamW'] = None
_OPTIMIZER_REGISTRY['RMSprop'] = None
_OPTIMIZER_REGISTRY['Nadam'] = None
_OPTIMIZER_REGISTRY['AdaGrad'] = None
_OPTIMIZER_REGISTRY['Ballistic'] = None
_OPTIMIZER_REGISTRY['Lion'] = None
_OPTIMIZER_REGISTRY['Muon'] = None
_OPTIMIZER_REGISTRY['Lion'] = None
_OPTIMIZER_REGISTRY['Muon'] = None


__all__ = [
    'BaseOptimizer',
    'register_optimizer',
    'get_optimizer',
    'list_available_optimizers',
    'list_implemented_optimizers',
    'get_optimizer_info',
    'print_optimizer_info',
]


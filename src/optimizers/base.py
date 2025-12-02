"""
Base optimizer template for implementing custom optimizers.

This module provides a base class that all custom optimizers should inherit from.
It follows PyTorch's Optimizer interface to ensure compatibility with the training loop.
"""

import torch
from torch.optim import Optimizer


class BaseOptimizer(Optimizer):
    """
    Base template for custom optimizer implementations.
    
    All custom optimizers should inherit from this class and implement the step() method.
    This ensures a consistent interface across all optimizers in the framework.
    
    Args:
        params (iterable): Iterable of parameters to optimize or dicts defining parameter groups
        defaults (dict): Dictionary containing default values of optimization options
    """
    
    def __init__(self, params, defaults):
        super(BaseOptimizer, self).__init__(params, defaults)
    
    def step(self, closure=None):
        """
        Performs a single optimization step.
        
        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss. Required for some optimizers.
                
        Returns:
            loss (Tensor, optional): The loss value if closure is provided
        """
        raise NotImplementedError("Subclasses must implement the step() method")
    
    @torch.no_grad()
    def _init_state(self, p):
        """
        Helper method to initialize optimizer state for a parameter.
        
        Args:
            p (Tensor): Parameter tensor
            
        Returns:
            state (dict): The state dictionary for this parameter
        """
        state = self.state[p]
        if len(state) == 0:
            # Initialize state here if needed
            state['step'] = 0
        return state


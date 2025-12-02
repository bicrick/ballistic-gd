"""
Template for implementing new optimizers.

Copy this file and replace TEMPLATE with your optimizer name.
Follow the structure below to ensure consistency with the framework.
"""

import torch
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('TEMPLATE')  # Replace 'TEMPLATE' with your optimizer name
class TEMPLATEOptimizer(Optimizer):
    """
    Implements TEMPLATE optimizer.
    
    [Add description of the optimizer and its update rule here]
    
    Update rule:
        [Mathematical formulation of the update]
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate. Default: [your default]
        [Add other hyperparameters here]
    
    Reference:
        [Add paper citation or reference if applicable]
    """
    
    def __init__(self, params, lr=1e-3, **kwargs):
        # Validate hyperparameters
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        
        # Set defaults
        defaults = dict(lr=lr, **kwargs)
        super(TEMPLATEOptimizer, self).__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.
        
        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss. Some optimizers require this.
        
        Returns:
            loss: The loss value if closure is provided, else None
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            # Extract hyperparameters
            lr = group['lr']
            # [Extract other hyperparameters]
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                
                # Get or initialize state
                state = self.state[p]
                
                if len(state) == 0:
                    # Initialize state variables
                    state['step'] = 0
                    # [Add other state variables like momentum buffers, etc.]
                
                # Update step counter
                state['step'] += 1
                
                # ============================================================
                # YOUR OPTIMIZER LOGIC HERE
                # ============================================================
                # 1. Extract state variables
                # 2. Compute intermediate values (momentum, adaptive rates, etc.)
                # 3. Update state variables
                # 4. Update parameters
                # ============================================================
                
                # Example: Simple SGD update
                # p.add_(grad, alpha=-lr)
        
        return loss


# ============================================================
# IMPLEMENTATION GUIDE
# ============================================================
#
# 1. REGISTRATION:
#    - Use @register_optimizer('YourOptimizerName') decorator
#    - This automatically adds your optimizer to the registry
#
# 2. CLASS NAME:
#    - Follow naming convention: YourOptimizerNameOptimizer
#    - Inherit from torch.optim.Optimizer
#
# 3. __init__:
#    - Accept params as first argument
#    - Add all hyperparameters with sensible defaults
#    - Validate inputs (learning rate, etc.)
#    - Call super().__init__(params, defaults)
#
# 4. step():
#    - Use @torch.no_grad() decorator for efficiency
#    - Handle optional closure if your optimizer needs it
#    - Loop through param_groups and params
#    - Initialize state on first use
#    - Implement your update logic
#    - Return loss if closure was provided
#
# 5. STATE VARIABLES:
#    - Use self.state[p] to store per-parameter state
#    - Common state variables:
#      * 'step': iteration counter
#      * 'exp_avg': first moment (momentum)
#      * 'exp_avg_sq': second moment (squared gradients)
#      * 'momentum_buffer': velocity for momentum
#
# 6. CONFIGURATION:
#    - Add default hyperparameters to src/config.py:
#      OPTIMIZER_DEFAULTS['YourOptimizer'] = {...}
#    - Add description to OPTIMIZER_DESCRIPTIONS
#    - Set status to 'implemented' in OPTIMIZER_STATUS
#
# 7. DOCUMENTATION:
#    - Write clear docstrings
#    - Include the mathematical update rule
#    - Add references to papers if applicable
#    - Update OPTIMIZERS.md with implementation details
#
# ============================================================


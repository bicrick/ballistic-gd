"""
Lion (EvoLved Sign Momentum) optimizer implementation.

Lion is a simple and memory-efficient optimizer discovered through program search.
It uses sign-based updates with dual momentum, achieving strong performance
while using less memory than Adam (no second moment storage).

Reference:
    Chen, X., et al. (2023). Symbolic Discovery of Optimization Algorithms.
    arXiv preprint arXiv:2302.06675.
"""

import torch
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('Lion')
class LionOptimizer(Optimizer):
    """
    Implements Lion optimizer (EvoLved Sign Momentum).
    
    Lion uses sign-based updates with interpolated momentum:
        c = β₁ * m + (1 - β₁) * g       # interpolate for update direction
        θ = θ - lr * sign(c) - lr * λ * θ  # sign update + decoupled weight decay
        m = β₂ * m + (1 - β₂) * g       # update momentum for next step
    
    Key properties:
    - Memory efficient: Only stores momentum (no second moment like Adam)
    - Sign-based updates: Uniform update magnitude across parameters
    - Decoupled weight decay: Applied directly to parameters, not gradients
    - Typically needs ~10x smaller learning rate than Adam
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate. Default: 1e-4
        betas (Tuple[float, float], optional): Coefficients for momentum.
            beta1 for update interpolation, beta2 for momentum update.
            Default: (0.9, 0.99)
        weight_decay (float, optional): Decoupled weight decay. Default: 0.0
    
    Reference:
        Chen, X., et al. (2023). Symbolic Discovery of Optimization Algorithms.
    """
    
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0, **kwargs):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super(LionOptimizer, self).__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.
        
        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        
        Returns:
            loss: The loss value if closure is provided, else None
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            lr = group['lr']
            weight_decay = group['weight_decay']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    # Momentum buffer
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                
                exp_avg = state['exp_avg']
                
                # Compute update direction: interpolate between momentum and gradient
                # c = beta1 * m + (1 - beta1) * g
                update = exp_avg.mul(beta1).add(grad, alpha=1 - beta1)
                
                # Apply sign-based update
                # θ = θ - lr * sign(c)
                p.add_(update.sign(), alpha=-lr)
                
                # Apply decoupled weight decay
                # θ = θ - lr * λ * θ
                if weight_decay != 0:
                    p.add_(p, alpha=-lr * weight_decay)
                
                # Update momentum for next iteration
                # m = beta2 * m + (1 - beta2) * g
                exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)
        
        return loss

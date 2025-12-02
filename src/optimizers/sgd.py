"""
Stochastic Gradient Descent (SGD) optimizer implementations.

This module contains implementations of vanilla SGD and SGD with momentum.
"""

import torch
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('SGD')
class SGDOptimizer(Optimizer):
    """
    Implements Stochastic Gradient Descent (vanilla, no momentum).
    
    The update rule is:
        θ_t = θ_{t-1} - lr * ∇L(θ_{t-1})
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float): Learning rate
        weight_decay (float, optional): Weight decay (L2 penalty). Default: 0
    """
    
    def __init__(self, params, lr=1e-2, weight_decay=0.0, **kwargs):
        # Accept but ignore extra kwargs for compatibility with config
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = dict(lr=lr, weight_decay=weight_decay)
        super(SGDOptimizer, self).__init__(params, defaults)
    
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
            weight_decay = group['weight_decay']
            lr = group['lr']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                d_p = p.grad
                
                # Add weight decay
                if weight_decay != 0:
                    d_p = d_p.add(p, alpha=weight_decay)
                
                # Update parameters
                p.add_(d_p, alpha=-lr)
        
        return loss


@register_optimizer('SGD_Momentum')
class SGDMomentumOptimizer(Optimizer):
    """
    Implements Stochastic Gradient Descent with Momentum.
    
    The update rule is:
        v_t = μ * v_{t-1} + ∇L(θ_{t-1})
        θ_t = θ_{t-1} - lr * v_t
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float): Learning rate
        momentum (float, optional): Momentum factor. Default: 0.9
        dampening (float, optional): Dampening for momentum. Default: 0
        weight_decay (float, optional): Weight decay (L2 penalty). Default: 0
        nesterov (bool, optional): Enables Nesterov momentum. Default: False
    """
    
    def __init__(self, params, lr=1e-2, momentum=0.9, dampening=0.0,
                 weight_decay=0.0, nesterov=False):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = dict(lr=lr, momentum=momentum, dampening=dampening,
                       weight_decay=weight_decay, nesterov=nesterov)
        super(SGDMomentumOptimizer, self).__init__(params, defaults)
    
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
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            lr = group['lr']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                d_p = p.grad
                
                # Add weight decay
                if weight_decay != 0:
                    d_p = d_p.add(p, alpha=weight_decay)
                
                # Apply momentum
                if momentum != 0:
                    param_state = self.state[p]
                    
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
                    
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf
                
                # Update parameters
                p.add_(d_p, alpha=-lr)
        
        return loss


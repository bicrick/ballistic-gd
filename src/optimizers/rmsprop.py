"""
RMSprop (Root Mean Square Propagation) optimizer implementation.

RMSprop adapts the learning rate for each parameter by dividing by a running
average of the magnitudes of recent gradients. This helps with non-stationary
objectives and is especially effective for RNNs.
"""

import torch
import math
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('RMSprop')
class RMSpropOptimizer(Optimizer):
    """
    Implements RMSprop optimizer.
    
    The update rule is:
        v_t = α * v_{t-1} + (1 - α) * (∇L(θ_{t-1}))²
        θ_t = θ_{t-1} - lr * ∇L(θ_{t-1}) / (√v_t + ε)
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate. Default: 1e-2
        alpha (float, optional): Smoothing constant (decay rate). Default: 0.99
        eps (float, optional): Term added to denominator for numerical stability. Default: 1e-8
        weight_decay (float, optional): Weight decay (L2 penalty). Default: 0
        momentum (float, optional): Momentum factor. Default: 0
        centered (bool, optional): If True, compute centered RMSprop (normalizes by
            variance estimate). Default: False
    
    Reference:
        Tieleman, T., & Hinton, G. (2012). Lecture 6.5-rmsprop: Divide the gradient
        by a running average of its recent magnitude. COURSERA: Neural networks for
        machine learning, 4(2), 26-31.
    """
    
    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-8,
                 weight_decay=0.0, momentum=0.0, centered=False, **kwargs):
        # Accept but ignore extra kwargs for compatibility with config
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= alpha:
            raise ValueError(f"Invalid alpha value: {alpha}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum:
            raise ValueError(f"Invalid momentum value: {momentum}")
        
        defaults = dict(lr=lr, alpha=alpha, eps=eps,
                       weight_decay=weight_decay, momentum=momentum,
                       centered=centered)
        super(RMSpropOptimizer, self).__init__(params, defaults)
    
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
            lr = group['lr']
            alpha = group['alpha']
            eps = group['eps']
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            centered = group['centered']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                
                # Add weight decay (L2 penalty)
                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of squared gradient values
                    state['square_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if momentum > 0:
                        state['momentum_buffer'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if centered:
                        # Exponential moving average of gradient values (for centering)
                        state['grad_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                
                square_avg = state['square_avg']
                state['step'] += 1
                
                # Update biased second moment estimate
                square_avg.mul_(alpha).addcmul_(grad, grad, value=1 - alpha)
                
                if centered:
                    grad_avg = state['grad_avg']
                    grad_avg.mul_(alpha).add_(grad, alpha=1 - alpha)
                    avg = square_avg.addcmul(grad_avg, grad_avg, value=-1).sqrt_().add_(eps)
                else:
                    avg = square_avg.sqrt().add_(eps)
                
                if momentum > 0:
                    buf = state['momentum_buffer']
                    buf.mul_(momentum).addcdiv_(grad, avg)
                    p.add_(buf, alpha=-lr)
                else:
                    p.addcdiv_(grad, avg, value=-lr)
        
        return loss


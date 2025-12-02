"""
Nadam (Nesterov-accelerated Adaptive Moment estimation) optimizer implementation.

Nadam combines Adam with Nesterov momentum, which looks ahead before making
the update. This often leads to faster convergence than standard Adam.
"""

import torch
import math
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('Nadam')
class NadamOptimizer(Optimizer):
    """
    Implements Nadam optimizer (Nesterov-accelerated Adam).
    
    Nadam incorporates Nesterov momentum into Adam by using the look-ahead
    gradient for the first moment estimate:
    
        m_t = β₁ * m_{t-1} + (1 - β₁) * ∇L(θ_{t-1})
        v_t = β₂ * v_{t-1} + (1 - β₂) * (∇L(θ_{t-1}))²
        m̂_t = m_t / (1 - β₁ᵗ)
        v̂_t = v_t / (1 - β₂ᵗ)
        
        # Nesterov look-ahead
        m̄_t = β₁ * m̂_t + (1 - β₁) * ∇L(θ_{t-1}) / (1 - β₁ᵗ)
        
        θ_t = θ_{t-1} - lr * m̄_t / (√v̂_t + ε)
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate. Default: 2e-3
        betas (Tuple[float, float], optional): Coefficients for computing
            running averages of gradient and its square. Default: (0.9, 0.999)
        eps (float, optional): Term added to denominator for numerical stability. Default: 1e-8
        weight_decay (float, optional): Weight decay (L2 penalty). Default: 0
        momentum_decay (float, optional): Momentum schedule decay. Default: 4e-3
    
    Reference:
        Dozat, T. (2016). Incorporating nesterov momentum into adam.
        ICLR Workshop, 2016.
    """
    
    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, momentum_decay=4e-3, **kwargs):
        # Accept but ignore extra kwargs for compatibility with config
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if momentum_decay < 0.0:
            raise ValueError(f"Invalid momentum_decay value: {momentum_decay}")
        
        defaults = dict(lr=lr, betas=betas, eps=eps,
                       weight_decay=weight_decay, momentum_decay=momentum_decay)
        super(NadamOptimizer, self).__init__(params, defaults)
    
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
            eps = group['eps']
            weight_decay = group['weight_decay']
            momentum_decay = group['momentum_decay']
            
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
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # For momentum schedule
                    state['m_schedule'] = 1.0
                
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                m_schedule = state['m_schedule']
                
                state['step'] += 1
                
                # Momentum schedule decay
                momentum_cache_t = beta1 * (1.0 - 0.5 * (0.96 ** (state['step'] * momentum_decay)))
                momentum_cache_t_1 = beta1 * (1.0 - 0.5 * (0.96 ** ((state['step'] + 1) * momentum_decay)))
                
                m_schedule_new = m_schedule * momentum_cache_t
                m_schedule_next = m_schedule_new * momentum_cache_t_1
                
                state['m_schedule'] = m_schedule_new
                
                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                
                # Compute bias-corrected first moment estimate
                exp_avg_hat = exp_avg / bias_correction1
                
                # Compute bias-corrected second raw moment estimate
                denom = (exp_avg_sq / bias_correction2).sqrt().add_(eps)
                
                # Nesterov momentum: look ahead by using momentum-updated gradient
                # This is the key difference from Adam
                grad_momentum = grad / bias_correction1
                exp_avg_nesterov = beta1 * exp_avg_hat + (1 - beta1) * grad_momentum
                
                # Update parameters
                p.addcdiv_(exp_avg_nesterov, denom, value=-lr)
        
        return loss


"""
AdamW (Adam with decoupled Weight decay) optimizer implementation.

AdamW improves upon Adam by decoupling weight decay from the gradient-based
update. This has been shown to improve generalization and is now the standard
approach for training transformers and other large models.
"""

import torch
import math
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('AdamW')
class AdamWOptimizer(Optimizer):
    """
    Implements AdamW optimizer (Adam with decoupled weight decay).
    
    The key difference from Adam is that weight decay is applied directly
    to the parameters rather than being added to the gradient:
    
        m_t = β₁ * m_{t-1} + (1 - β₁) * ∇L(θ_{t-1})
        v_t = β₂ * v_{t-1} + (1 - β₂) * (∇L(θ_{t-1}))²
        m̂_t = m_t / (1 - β₁ᵗ)
        v̂_t = v_t / (1 - β₂ᵗ)
        θ_t = θ_{t-1} - lr * (m̂_t / (√v̂_t + ε) + λ * θ_{t-1})
        
    where λ is the weight decay coefficient applied directly to parameters.
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate. Default: 1e-3
        betas (Tuple[float, float], optional): Coefficients for computing
            running averages of gradient and its square. Default: (0.9, 0.999)
        eps (float, optional): Term added to denominator for numerical stability. Default: 1e-8
        weight_decay (float, optional): Weight decay coefficient (decoupled). Default: 1e-2
        amsgrad (bool, optional): Whether to use AMSGrad variant. Default: False
    
    Reference:
        Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization.
        arXiv preprint arXiv:1711.05101.
    """
    
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=1e-2, amsgrad=False, **kwargs):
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
        
        defaults = dict(lr=lr, betas=betas, eps=eps,
                       weight_decay=weight_decay, amsgrad=amsgrad)
        super(AdamWOptimizer, self).__init__(params, defaults)
    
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
            amsgrad = group['amsgrad']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                
                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                if amsgrad:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                
                state['step'] += 1
                
                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                
                if amsgrad:
                    # Maintains the maximum of all 2nd moment running avg. till now
                    torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    # Use the max for normalizing running avg. of gradient
                    denom = max_exp_avg_sq.sqrt().add_(eps)
                else:
                    denom = exp_avg_sq.sqrt().add_(eps)
                
                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = lr / bias_correction1
                
                # Compute bias-corrected second moment estimate denominator
                bias_correction2_sqrt = math.sqrt(bias_correction2)
                
                # AdamW: Apply weight decay directly to parameters (decoupled)
                # This is the key difference from Adam
                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)
                
                # Update parameters with adaptive learning rate
                p.addcdiv_(exp_avg, denom, value=-step_size * bias_correction2_sqrt)
        
        return loss


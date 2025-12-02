"""
AdaGrad (Adaptive Gradient) optimizer implementation.

AdaGrad adapts the learning rate for each parameter based on the historical
sum of squared gradients. This makes it well-suited for sparse data and
convex optimization problems.
"""

import torch
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('AdaGrad')
class AdaGradOptimizer(Optimizer):
    """
    Implements AdaGrad optimizer.
    
    AdaGrad is one of the first adaptive learning rate methods. It accumulates
    the squared gradients over all time steps:
    
        G_t = G_{t-1} + (nabla L(theta_{t-1}))^2
        theta_t = theta_{t-1} - lr * nabla L(theta_{t-1}) / (sqrt(G_t) + eps)
    
    The learning rate is divided by the square root of the sum of all past
    squared gradients. This causes the learning rate to decrease over time,
    which can be beneficial for convex problems but may cause premature
    convergence in non-convex settings.
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate. Default: 1e-2
        lr_decay (float, optional): Learning rate decay. Default: 0
        eps (float, optional): Term added to denominator for numerical stability. Default: 1e-10
        weight_decay (float, optional): Weight decay (L2 penalty). Default: 0
        initial_accumulator_value (float, optional): Initial value for the accumulator.
            A non-zero value helps with the initial learning rate. Default: 0
    
    Reference:
        Duchi, J., Hazan, E., & Singer, Y. (2011). Adaptive subgradient methods
        for online learning and stochastic optimization. Journal of machine
        learning research, 12(7).
    """
    
    def __init__(self, params, lr=1e-2, lr_decay=0.0, eps=1e-10,
                 weight_decay=0.0, initial_accumulator_value=0.0, **kwargs):
        # Accept but ignore extra kwargs for compatibility with config
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if lr_decay < 0.0:
            raise ValueError(f"Invalid lr_decay value: {lr_decay}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if initial_accumulator_value < 0.0:
            raise ValueError(f"Invalid initial_accumulator_value: {initial_accumulator_value}")
        
        defaults = dict(lr=lr, lr_decay=lr_decay, eps=eps,
                       weight_decay=weight_decay,
                       initial_accumulator_value=initial_accumulator_value)
        super(AdaGradOptimizer, self).__init__(params, defaults)
    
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
            lr_decay = group['lr_decay']
            eps = group['eps']
            weight_decay = group['weight_decay']
            initial_accumulator_value = group['initial_accumulator_value']
            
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
                    # Sum of squared gradients (accumulator)
                    state['sum'] = torch.full_like(
                        p, 
                        initial_accumulator_value,
                        memory_format=torch.preserve_format
                    )
                
                state['step'] += 1
                sum_sq_grad = state['sum']
                
                # Accumulate squared gradients
                # This is the key difference from RMSprop - we accumulate all history
                sum_sq_grad.addcmul_(grad, grad, value=1)
                
                # Apply learning rate decay if specified
                clr = lr / (1 + (state['step'] - 1) * lr_decay)
                
                # Compute the adaptive learning rate
                std = sum_sq_grad.sqrt().add_(eps)
                
                # Update parameters
                p.addcdiv_(grad, std, value=-clr)
        
        return loss


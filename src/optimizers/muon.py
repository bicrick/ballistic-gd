"""
Muon optimizer implementation.

Muon orthogonalizes gradients using Newton-Schulz iteration before applying
momentum-based updates. This improves optimization geometry through better
conditioning of the gradient updates.

The orthogonalization is applied to 2D+ parameters (weight matrices).
For 1D parameters (biases, gains), standard momentum SGD is used.

Reference:
    Jordan, K. (2024). Muon: An optimizer for hidden layers in neural networks.
    https://github.com/KellerJordan/Muon
"""

import torch
from torch.optim import Optimizer
from . import register_optimizer


def newton_schulz_orthogonalize(G, num_iters=5):
    """
    Orthogonalize a matrix using Newton-Schulz iteration.
    
    The Newton-Schulz iteration converges to the orthogonal polar factor:
        X_{k+1} = X_k @ (1.5*I - 0.5*X_k^T @ X_k)
    
    Args:
        G: Input matrix to orthogonalize (gradient matrix)
        num_iters: Number of Newton-Schulz iterations
    
    Returns:
        Orthogonalized matrix
    """
    # Normalize the matrix
    norm = G.norm()
    if norm < 1e-8:
        return G
    G = G / norm
    
    # For non-square matrices, we need to handle the shape
    # Reshape to 2D if needed
    original_shape = G.shape
    if G.dim() > 2:
        G = G.view(G.shape[0], -1)
    
    # Make sure we're working with the right dimensions for matrix multiply
    # If G is (m, n) with m < n, transpose to work with (n, m) then transpose back
    transposed = False
    if G.shape[0] < G.shape[1]:
        G = G.T
        transposed = True
    
    # Newton-Schulz iterations
    for _ in range(num_iters):
        # X = X @ (1.5*I - 0.5*X^T@X)
        # Equivalent to: X = 1.5*X - 0.5*X@X^T@X for tall matrices
        A = G.T @ G
        G = G @ (torch.eye(A.shape[0], device=G.device, dtype=G.dtype) * 1.5 - 0.5 * A)
    
    # Transpose back if needed
    if transposed:
        G = G.T
    
    # Reshape back to original shape
    G = G.view(original_shape)
    
    return G


@register_optimizer('Muon')
class MuonOptimizer(Optimizer):
    """
    Implements Muon optimizer with Newton-Schulz orthogonalization.
    
    For 2D+ parameters (weight matrices):
        G = orthogonalize(∇L)          # Newton-Schulz orthogonalization
        v = μ * v + G                   # momentum
        θ = θ - lr * v - lr * λ * θ    # update with weight decay
    
    For 1D parameters (biases, gains):
        v = μ * v + ∇L                  # standard momentum
        θ = θ - lr * v - lr * λ * θ    # update with weight decay
    
    Key properties:
    - Orthogonalization improves conditioning of weight matrix updates
    - Particularly effective for hidden layer weights in deep networks
    - Uses standard momentum SGD for 1D parameters
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate. Default: 0.02
        momentum (float, optional): Momentum coefficient. Default: 0.95
        weight_decay (float, optional): Weight decay. Default: 0.0
        ns_steps (int, optional): Number of Newton-Schulz iterations. Default: 5
    """
    
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, 
                 ns_steps=5, **kwargs):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0 or momentum >= 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps value: {ns_steps}")
        
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                       ns_steps=ns_steps)
        super(MuonOptimizer, self).__init__(params, defaults)
    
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
            momentum = group['momentum']
            weight_decay = group['weight_decay']
            ns_steps = group['ns_steps']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                
                buf = state['momentum_buffer']
                
                # Apply orthogonalization only to 2D+ parameters (weight matrices)
                if p.dim() >= 2:
                    # Orthogonalize gradient using Newton-Schulz
                    grad = newton_schulz_orthogonalize(grad, num_iters=ns_steps)
                
                # Update momentum buffer: v = μ * v + g
                buf.mul_(momentum).add_(grad)
                
                # Apply weight decay (decoupled)
                if weight_decay != 0:
                    p.add_(p, alpha=-lr * weight_decay)
                
                # Update parameters: θ = θ - lr * v
                p.add_(buf, alpha=-lr)
        
        return loss

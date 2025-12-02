import torch
from torch.optim import Optimizer
import math

class SkeletonOptimizer(Optimizer):
    """
    A skeleton optimizer to serve as a template for physical analog algorithms.
    Implements a basic SGD step to demonstrate where custom logic should go.
    """
    def __init__(self, params, lr=1e-3, momentum=0):
        if lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if momentum < 0.0:
            raise ValueError("Invalid momentum value: {}".format(momentum))
            
        defaults = dict(lr=lr, momentum=momentum)
        super(SkeletonOptimizer, self).__init__(params, defaults)

    def step(self, closure=None):
        """
        Performs a single optimization step.
        
        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            momentum = group['momentum']
            lr = group['lr']

            for p in group['params']:
                if p.grad is None:
                    continue
                
                # Gradients (d_p) can be thought of as "Forces"
                d_p = p.grad.data
                
                # --- PHYSICAL ANALOG LOGIC GOES HERE ---
                # Example: State often includes velocity (momentum buffer)
                
                param_state = self.state[p]
                
                # If using momentum, initialize velocity buffer if not present
                if momentum != 0:
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(d_p).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        # Velocity update: v = m * v + g
                        buf.mul_(momentum).add_(d_p)
                    
                    # Use velocity for update instead of raw gradient
                    d_p = buf

                # Position update: x = x - lr * force/velocity
                p.data.add_(d_p, alpha=-lr)

        return loss

class BallisticOptimizer(Optimizer):
    """
    Ballistic SGD Optimizer (Rolling & Flying Stick).
    
    Physics Analog:
    - "Rolling": Standard SGD Momentum on the surface.
    - "Flying": If the ground drops away (Cliff) or we jump (Ramp), we detach.
    - "Landing": Inelastic collision. We crash into the ground and immediately 
      resume rolling, matching the slope's vertical velocity.
    - "Fast-Forward": If flying, we simulate multiple steps to find the landing spot immediately.
    """
    def __init__(self, params, lr=1e-3, momentum=0.9, gravity=0.001, dt=1.0, max_air_steps=20, 
                 max_bisection_iters=10, collision_tol=1e-3, collision_subset_pct=100.0, 
                 betas=(0.9, 0.999), eps=1e-8, debug=True):
        defaults = dict(lr=lr, momentum=momentum, gravity=gravity, dt=dt, 
                       max_air_steps=max_air_steps, max_bisection_iters=max_bisection_iters,
                       collision_tol=collision_tol, collision_subset_pct=collision_subset_pct,
                       betas=betas, eps=eps, debug=debug)
        super(BallisticOptimizer, self).__init__(params, defaults)
        
        # Flag for training loop to know we need collision closure
        self.requires_collision_closure = True
        
        self.h = None
        self.v_h = 0.0
        self.prev_loss = None
        self.flying = False

    def _solve_collision(self, params_old, params_new, h_old, v_h_old, dt, g, closure, 
                        max_iters, tol, debug):
        """
        Use bisection to find the exact point where the ballistic trajectory
        intersects the loss surface.
        
        Args:
            params_old: List of parameter tensors at start of step
            params_new: List of parameter tensors at end of step (may penetrate surface)
            h_old: Height (loss) at start of step
            v_h_old: Vertical velocity at start of step
            dt: Time step
            g: Gravity
            closure: Function to evaluate loss
            max_iters: Maximum bisection iterations
            tol: Convergence tolerance for |h_pred - loss_actual|
            debug: Whether to print debug info
            
        Returns:
            t_collision: Fraction of step [0,1] where collision occurs
        """
        t_low = 0.0
        t_high = 1.0
        
        with torch.no_grad():
            for iteration in range(max_iters):
                t_mid = (t_low + t_high) / 2.0
                
                # Interpolate parameters to t_mid
                for p_idx, p in enumerate(self.param_groups[0]['params']):
                    p.data = params_old[p_idx] + t_mid * (params_new[p_idx] - params_old[p_idx])
                
                # Predict height at t_mid using ballistic physics
                t_elapsed = t_mid * dt
                h_pred_mid = h_old + v_h_old * t_elapsed - 0.5 * g * (t_elapsed ** 2)
                
                # Evaluate actual loss at t_mid
                loss_mid = closure().item()
                
                # Check which side of surface we're on
                penetration = h_pred_mid - loss_mid
                
                if penetration > 0:
                    # Still above surface (h_pred > loss), collision is further along
                    t_low = t_mid
                else:
                    # Below surface (h_pred < loss), collision is earlier
                    t_high = t_mid
                
                # Check convergence
                if abs(penetration) < tol:
                    if debug:
                        print(f"  [BISECT] Converged at t={t_mid:.4f} after {iteration+1} iterations")
                    break
            
            return t_mid

    def step(self, closure, collision_closure=None):
        if closure is None:
            raise RuntimeError("BallisticOptimizer requires closure")
        
        # Use collision closure for accurate collision detection if provided
        if collision_closure is None:
            collision_closure = closure
        
        group = self.param_groups[0]
        lr = group['lr']
        mu = group['momentum']
        g = group['gravity']
        dt = group['dt']
        max_air_steps = group['max_air_steps']
        max_bisection_iters = group['max_bisection_iters']
        collision_tol = group['collision_tol']
        debug = group['debug']
        
        # --- Initialization ---
        if self.h is None:
            # Initial evaluation with ground closure
            loss = closure()
            loss_val = loss.item()
            self.h = loss_val
            self.prev_loss = loss_val
            # Initialize state (Adam state will be initialized on first grounded update)
            for p in group['params']:
                state = self.state[p]
                if 'velocity' not in state:
                    state['velocity'] = torch.zeros_like(p.data)
            if debug: print(f"[INIT] Ballistic Optimizer (Adam-based) at h={self.h:.4f}")
            return loss
        
        # --- Compute gradients when grounded ---
        # When on the ground, we need fresh gradients to update velocity
        if not self.flying:
            loss_ground = closure()  # Compute gradients on mini-batch
            
            # Get Adam hyperparameters
            beta1, beta2 = group['betas']
            eps = group['eps']
            
            # Update parameters using Adam (when grounded)
            with torch.no_grad():
                for p in group['params']:
                    if p.grad is None: continue
                    grad = p.grad.data
                    state = self.state[p]
                    
                    # Initialize Adam state if needed
                    if 'step' not in state:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p.data)  # First moment
                        state['exp_avg_sq'] = torch.zeros_like(p.data)  # Second moment
                    
                    exp_avg = state['exp_avg']
                    exp_avg_sq = state['exp_avg_sq']
                    state['step'] += 1
                    
                    # Adam update
                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    
                    # Bias correction
                    bias_correction1 = 1 - beta1 ** state['step']
                    bias_correction2 = 1 - beta2 ** state['step']
                    step_size = lr / bias_correction1
                    
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    
                    # Store velocity for ballistic motion (use Adam's effective step)
                    state['velocity'] = -step_size * exp_avg / denom
        
        # --- Physics Simulation with Bisection Collision Detection ---
        steps_simulated = 0
        
        while steps_simulated < max_air_steps:
            steps_simulated += 1
            
            # Save current parameters before taking step
            params_old = [p.data.clone() for p in group['params']]
            h_old = self.h
            v_h_old = self.v_h
            
            # Take one ballistic step
            with torch.no_grad():
                for p in group['params']:
                    state = self.state[p]
                    p.add_(state['velocity'])
            
            # Predict vertical physics at new position
            h_pred = self.h + self.v_h * dt - 0.5 * g * (dt ** 2)
            v_h_pred = self.v_h - g * dt
            
            # Evaluate actual loss at new position using collision closure
            loss_new = collision_closure()
            loss_new_val = loss_new.item()
            
            # Save new parameters in case we need them for bisection
            params_new = [p.data.clone() for p in group['params']]
            
            # Check for collision: did we penetrate the surface?
            penetration = h_pred - loss_new_val
            
            if penetration > 0:
                # No collision: we're above the surface (h_pred > loss)
                if not self.flying:
                    if debug: 
                        print(f"[TAKEOFF] Ground dropped (L={loss_new_val:.4f} < h={h_pred:.4f})")
                
                self.flying = True
                self.h = h_pred
                self.v_h = v_h_pred
                self.prev_loss = loss_new_val
                
                # Continue flying
                continue
                
            else:
                # Collision detected: h_pred <= loss (we penetrated)
                if self.flying:
                    # We were flying and hit the ground - find exact collision point
                    if debug:
                        print(f"[COLLISION] Penetration detected: h_pred={h_pred:.4f}, loss={loss_new_val:.4f}")
                    
                    # Use bisection to find exact collision point
                    t_collision = self._solve_collision(
                        params_old, params_new, h_old, v_h_old, dt, g,
                        collision_closure, max_bisection_iters, collision_tol, debug
                    )
                    
                    # Move parameters to exact collision point
                    with torch.no_grad():
                        for p_idx, p in enumerate(group['params']):
                            p.data = params_old[p_idx] + t_collision * (params_new[p_idx] - params_old[p_idx])
                    
                    # Compute physics state at collision
                    t_elapsed = t_collision * dt
                    h_collision = h_old + v_h_old * t_elapsed - 0.5 * g * (t_elapsed ** 2)
                    
                    # Evaluate loss at collision point
                    loss_collision = collision_closure()
                    loss_collision_val = loss_collision.item()
                    
                    if debug:
                        print(f"[LAND] Impact at loss={loss_collision_val:.4f} after {steps_simulated} steps")
                    
                    # Land: inelastic collision
                    self.flying = False
                    self.h = loss_collision_val
                    self.prev_loss = loss_collision_val
                    self.v_h = 0.0  # Inelastic collision zeros vertical velocity
                    
                    if debug:
                        print(f"  [LAND_COMPLETE] Will compute fresh gradients on next step")
                    
                    # Return collision loss (from full batch)
                    # Next step() call will be grounded and will compute fresh gradients
                    return loss_collision
                    
                else:
                    # We were on ground and stayed on ground (normal rolling)
                    # Note: loss_new_val is from collision_closure (full batch for accuracy)
                    self.h = loss_new_val
                    
                    # Update vertical velocity based on slope
                    dh = loss_new_val - self.prev_loss
                    self.v_h = dh / dt
                    self.prev_loss = loss_new_val
                    
                    # Return mini-batch loss (already computed at line 185)
                    # This has gradients and is used for training statistics
                    return loss_ground
        
        # Max air steps reached while still flying
        if debug:
            print(f"[MAX_AIR] Reached max_air_steps={max_air_steps}, still flying")
        return loss_new

def optimizer_zero_grad(optimizer):
    for group in optimizer.param_groups:
        for p in group['params']:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

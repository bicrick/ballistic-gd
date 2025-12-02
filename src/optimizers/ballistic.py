"""
Ballistic Gradient Descent optimizer with Momentum.

A physics-inspired optimizer that simulates a ball rolling and flying through
the loss landscape. Uses SGD with momentum when grounded and ballistic physics
when airborne, creating a coherent physical analog where the same velocity
drives both states.
"""

import torch
from torch.optim import Optimizer
from . import register_optimizer


@register_optimizer('Ballistic')
class BallisticOptimizer(Optimizer):
    """
    Ballistic Gradient Descent with Momentum.
    
    A physically-inspired optimizer that simulates a ball rolling and flying through
    the loss landscape. Uses SGD with momentum when grounded (on the loss surface)
    and ballistic physics when airborne.
    
    Physical Model:
    - When grounded: Rolls using momentum-based SGD (velocity accumulates gradients)
    - When velocity exceeds surface slope: Takes off (becomes airborne)
    - When airborne: Follows parabolic trajectory under gravity
    - On landing: Inelastic collision (vertical velocity zeroed, horizontal preserved)
    
    The same 'velocity' drives both grounded and airborne motion, making this
    a coherent physical analog throughout.
    
    Args:
        params (iterable): Iterable of parameters to optimize
        lr (float, optional): Learning rate for SGD. Default: 0.01
        momentum (float, optional): Momentum coefficient for velocity accumulation. Default: 0.9
        gravity (float, optional): Gravity strength for ballistic motion. Default: 0.001
        dt (float, optional): Time step for physics simulation. Default: 1.0
        max_air_steps (int, optional): Maximum steps to simulate while flying. Default: 20
        collision_tol (float, optional): Tolerance for collision detection. Default: 1e-3
        collision_subset_pct (float, optional): Percentage of data for collision detection. Default: 100.0
        restitution (float, optional): Coefficient of restitution for landing (0=inelastic, 1=elastic). Default: 0.0
        debug (bool, optional): Enable debug output. Default: True
    """
    
    def __init__(self, params, lr=0.01, momentum=0.9, gravity=0.001, dt=1.0, max_air_steps=20, 
                 collision_tol=1e-3, collision_subset_pct=100.0, restitution=0.0, debug=True):
        defaults = dict(lr=lr, momentum=momentum, gravity=gravity, dt=dt, 
                       max_air_steps=max_air_steps,
                       collision_tol=collision_tol, collision_subset_pct=collision_subset_pct,
                       restitution=restitution, debug=debug)
        super(BallisticOptimizer, self).__init__(params, defaults)
        
        # Flag for training loop to know we need collision closure
        self.requires_collision_closure = True
        
        self.h = None
        self.v_h = 0.0
        self.prev_loss = None
        self.flying = False
        self.logger = None  # Optional logger for clean tqdm integration
    
    def set_logger(self, logger):
        """Set a logger for event reporting (used by training loop)."""
        self.logger = logger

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
                
                # LOG EVERY ITERATION - TEMPORARY DEBUG
                if debug and self.logger:
                    self.logger.log('BISECT_ITER', 
                                  f"Iter {iteration+1}: t={t_mid:.6f}, "
                                  f"h_pred={h_pred_mid:.6f}, loss={loss_mid:.6f}, "
                                  f"penetration={penetration:.6f}, tol={tol:.6f}",
                                  iteration=iteration+1, t=t_mid, penetration=penetration)
                
                if penetration > 0:
                    # Still above surface (h_pred > loss), collision is further along
                    t_low = t_mid
                else:
                    # Below surface (h_pred < loss), collision is earlier
                    t_high = t_mid
                
                # Check convergence
                if abs(penetration) < tol:
                    if debug and self.logger:
                        self.logger.log('COLLISION', f"CONVERGED at t={t_mid:.6f} after {iteration+1} iters, penetration={penetration:.6f}",
                                      t=t_mid, iterations=iteration+1)
                    break
            
            return t_mid

    def step(self, closure, collision_closure=None):
        """
        Performs a single optimization step.
        
        Args:
            closure (callable): A closure that reevaluates the model and returns the loss
                (required for Ballistic optimizer)
            collision_closure (callable, optional): A closure for collision detection when flying.
                Only used when airborne. If not provided, uses the main closure.
        
        Returns:
            loss: The loss tensor
        """
        if closure is None:
            raise RuntimeError("BallisticOptimizer requires closure")
        
        # Collision closure is only used when flying - for landing detection
        if collision_closure is None:
            collision_closure = closure
        
        group = self.param_groups[0]
        lr = group['lr']
        momentum = group['momentum']
        g = group['gravity']
        dt = group['dt']
        max_air_steps = group['max_air_steps']
        debug = group['debug']
        
        # --- Initialization ---
        if self.h is None:
            loss = closure()
            loss_val = loss.item()
            self.h = loss_val
            self.prev_loss = loss_val
            for p in group['params']:
                state = self.state[p]
                if 'velocity' not in state:
                    state['velocity'] = torch.zeros_like(p.data)
            if debug and self.logger:
                self.logger.log('INIT', f"Ballistic SGD at h={self.h:.4f}", h=self.h)
            return loss
        
        # =====================================================================
        # GROUNDED PATH: SGD with momentum, using collision_closure for physics
        # =====================================================================
        if not self.flying:
            # Compute gradients on mini-batch (for SGD update)
            loss_ground = closure()
            
            # Update parameters using SGD with momentum
            with torch.no_grad():
                for p in group['params']:
                    if p.grad is None: 
                        continue
                    
                    grad = p.grad.data
                    state = self.state[p]
                    velocity = state['velocity']
                    
                    # SGD with momentum: velocity = momentum * velocity - lr * gradient
                    velocity.mul_(momentum).add_(grad, alpha=-lr)
                    
                    # Update parameters
                    p.data.add_(velocity)
            
            # Use collision_closure for consistent height tracking (not noisy mini-batch)
            loss_surface = collision_closure()
            loss_surface_val = loss_surface.item()
            
            # Predict where we should be based on physics (parabola under gravity)
            h_pred = self.h + self.v_h * dt - 0.5 * g * (dt ** 2)
            v_h_pred = self.v_h - g * dt
            
            # Check for takeoff: is our trajectory above the surface?
            penetration = h_pred - loss_surface_val
            
            if penetration > 0:
                # TAKEOFF: We're above the surface
                if debug and self.logger: 
                    self.logger.log('TAKEOFF', f"L={loss_surface_val:.4f}",
                                  loss=loss_surface_val, h_pred=h_pred)
                
                self.flying = True
                self.h = h_pred
                self.v_h = v_h_pred
                self.prev_loss = loss_surface_val
                
                # Continue to flight simulation below
            else:
                # GROUNDED: Still rolling on surface
                self.h = loss_surface_val
                
                # Update vertical velocity based on slope
                dh = loss_surface_val - self.prev_loss
                self.v_h = dh / dt
                self.prev_loss = loss_surface_val
                
                # Return mini-batch loss (has gradients for training stats)
                return loss_ground
        
        # =====================================================================
        # FLYING PATH: Use collision_closure for accurate landing detection
        # =====================================================================
        steps_simulated = 0
        loss_new = None
        
        while steps_simulated < max_air_steps and self.flying:
            steps_simulated += 1
            
            # Save current state
            params_old = [p.data.clone() for p in group['params']]
            h_old = self.h
            v_h_old = self.v_h
            
            # Take one ballistic step (move in parameter space)
            with torch.no_grad():
                for p in group['params']:
                    state = self.state[p]
                    p.add_(state['velocity'])
            
            # Predict height using ballistic physics
            h_pred = self.h + self.v_h * dt - 0.5 * g * (dt ** 2)
            v_h_pred = self.v_h - g * dt
            
            # Evaluate actual loss using collision closure (stable surface)
            loss_new = collision_closure()
            loss_new_val = loss_new.item()
            
            # Save new parameters for potential landing interpolation
            params_new = [p.data.clone() for p in group['params']]
            
            # Check for collision: did we hit the surface?
            penetration = h_pred - loss_new_val
            
            if penetration > 0:
                # Still above surface - continue flying
                self.h = h_pred
                self.v_h = v_h_pred
                self.prev_loss = loss_new_val
                continue
            else:
                # LANDING: We hit the surface
                # Use midpoint approximation for landing position
                t_collision = 0.5
                
                with torch.no_grad():
                    for p_idx, p in enumerate(group['params']):
                        p.data = params_old[p_idx] + t_collision * (params_new[p_idx] - params_old[p_idx])
                
                # Evaluate loss at landing point
                loss_collision = collision_closure()
                loss_collision_val = loss_collision.item()
                
                if debug and self.logger:
                    self.logger.log('LAND', f"Landed at loss={loss_collision_val:.4f} after {steps_simulated} air steps",
                                  loss=loss_collision_val, steps=steps_simulated)
                
                # Land: apply restitution (0=inelastic, 1=elastic)
                # Bounce back with reduced vertical velocity
                restitution = group['restitution']
                self.flying = False
                self.h = loss_collision_val
                self.prev_loss = loss_collision_val
                self.v_h = -restitution * v_h_pred  # Reverse and scale by restitution
                
                return loss_collision
        
        # Max air steps reached while still flying
        if debug and self.logger:
            self.logger.log('MAX_AIR', f"Reached max_air_steps={max_air_steps}, forcing landing",
                          max_steps=max_air_steps)
        
        # Force landing (no restitution on forced landing - treat as hard stop)
        self.flying = False
        if loss_new is not None:
            self.h = loss_new.item()
            self.prev_loss = self.h
        self.v_h = 0.0  # Hard stop on forced landing
        
        return loss_new if loss_new is not None else closure()


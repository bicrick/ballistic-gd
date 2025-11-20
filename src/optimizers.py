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
    Ballistic Gradient Descent Optimizer.
    Simulates a ball dropping onto the loss landscape.
    
    Event-Driven: One step() call advances the simulation until the NEXT collision.
    
    State:
    - h: Height of the ball above the loss=0 plane.
    - v_h: Vertical velocity.
    - v_theta: Horizontal velocity (parameter updates).
    """
    def __init__(self, params, gravity=9.8, elasticity=0.8, drop_height=1.0, 
                 dt=0.01, solver_steps=10, debug=True):
        defaults = dict(
            gravity=gravity, 
            elasticity=elasticity, 
            drop_height=drop_height,
            dt=dt,
            solver_steps=solver_steps,
            debug=debug
        )
        super(BallisticOptimizer, self).__init__(params, defaults)
        
        # Global physical state (scalars)
        self.h = None  # Will initialize on first step
        self.v_h = 0.0
        
        # Initialize velocity state for parameters
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                if 'velocity' not in state:
                    state['velocity'] = torch.zeros_like(p.data)

    def _get_total_kinetic_energy(self):
        ke_theta = 0.0
        for group in self.param_groups:
            for p in group['params']:
                v = self.state[p]['velocity']
                ke_theta += torch.sum(v**2).item()
        
        ke_h = self.v_h**2
        return 0.5 * (ke_theta + ke_h)

    def step(self, closure):
        """
        Performs a single optimization step using Ballistic physics.
        Requires a closure that calculates loss.
        
        This function runs a loop simulating 'dt' steps until a collision occurs.
        """
        if closure is None:
            raise RuntimeError("BallisticOptimizer requires a closure that returns the loss")

        group = self.param_groups[0]
        g = group['gravity']
        e = group['elasticity']
        dt = group['dt']
        solver_steps = group['solver_steps']
        debug = group['debug']

        # 1. Calculate current loss L(0)
        # Note: closure() already calls backward(), so we don't need to call it again
        loss = closure()
        loss_val = loss.item()
        
        # Initialize height if first step
        if self.h is None:
            self.h = loss_val + group['drop_height']
            if debug:
                print(f"\n[INIT] Ballistic Optimizer. Drop Height: {self.h:.4f} (Surface: {loss_val:.4f})")
                
            # Optimization: First drop can be analytical!
            # We know v_theta = 0, so Loss is constant during fall.
            # Time to impact: h(t) = h_0 - 0.5*g*t^2 = Loss
            # 0.5*g*t^2 = h_0 - Loss
            # t = sqrt(2*(h_0 - Loss)/g)
            
            delta_h = self.h - loss_val
            if delta_h > 0:
                t_drop = math.sqrt(2 * delta_h / g)
                # Advance state to impact
                self.v_h = -g * t_drop
                self.h = loss_val
                if debug:
                    print(f"[INIT] Jumping to impact at t={t_drop:.4f}, v_h={self.v_h:.4f}")
                
                # Now we are AT the surface (or epsilon above).
                # We need to trigger the bounce logic.
                # But the rest of the function expects to FIND a collision.
                # Let's just set state and let the collision check immediately trigger?
                # Or handle bounce explicitly here?
                # Explicit bounce is cleaner for this special case.
                
                # Compute bounce
                # Note: closure() already calls zero_grad() and backward() internally
                loss_final = closure()
                
                # Reflection Logic (shared code, should refactor)
                self._reflect_velocity(loss_final, e)
                
                # Return immediately after first bounce?
                # Yes, "One step = One collision"
                return loss

        # Safety reset if we somehow clipped through floor
        if self.h < loss_val:
            if debug:
                print(f"[WARN] Tunneling detected at start of step! h={self.h:.6f} < Loss={loss_val:.6f}")
            self.h = loss_val + 1e-4
            self.v_h = abs(self.v_h) * e # Bounce up if we were underground
        
        # Collect all params and velocities into flat lists/tensors for easier math
        params = []
        velocities = []
        grads = []
        
        for grp in self.param_groups:
            for p in grp['params']:
                if p.grad is None: continue
                params.append(p)
                vel = self.state[p]['velocity']
                # Ensure velocity is on same device as parameter
                if vel.device != p.device:
                    vel = vel.to(p.device)
                    self.state[p]['velocity'] = vel
                velocities.append(vel)
                grads.append(p.grad)

        # --- Event-Driven Simulation Loop ---
        total_flight_time = 0.0
        max_flight_time = 2.0 # Safety break
        collision_occurred = False
        
        if debug: print(f"\n--- Simulation Loop Start (h={self.h:.4f}) ---")
        
        while not collision_occurred:
            # Check safety break
            if total_flight_time > max_flight_time:
                if debug: print(f"[WARN] Max flight time exceeded! Forcing return.")
                break
            
            # Snapshot start of micro-step
            h_0 = self.h
            v_h0 = self.v_h
            
            # Helper to compute collision function f(t) = h(t) - L(theta(t))
            def evaluate_collision(t):
                # Predict H(t)
                h_t = h_0 + v_h0 * t - 0.5 * g * (t**2)
                v_h_t = v_h0 - g * t
                
                # Predict Theta(t) temporarily
                with torch.no_grad():
                    for i, p in enumerate(params):
                        p.add_(velocities[i], alpha=t)
                
                # Calculate Loss at Theta(t)
                # Note: closure() already calls zero_grad() and backward() internally
                loss_t = closure()
                l_t = loss_t.item()
                
                # Calculate directional derivative: grad_L . v_theta
                # f'(t) = v_h(t) - (grad_L . v_theta)
                dot_prod = 0.0
                for i, p in enumerate(params):
                    if p.grad is not None:
                        dot_prod += torch.sum(p.grad * velocities[i]).item()
                
                f_t = h_t - l_t
                f_prime_t = v_h_t - dot_prod
                
                # Revert parameter positions
                with torch.no_grad():
                    for i, p in enumerate(params):
                        p.add_(velocities[i], alpha=-t)
                        
                return f_t, f_prime_t, h_t, l_t, v_h_t

            # --- Collision Detection ---
            t_collision = None
            
            # Check Midpoint & Endpoint
            f_mid, _, _, _, _ = evaluate_collision(dt * 0.5)
            f_dt, _, _, _, _ = evaluate_collision(dt)
            
            solver_guess = None
            
            if f_mid < 0:
                 solver_guess = dt * 0.25
                 # if debug: print(f"  [Sub-step] Midpoint potential collision")
            elif f_dt < 0: 
                solver_guess = dt * 0.75
                # if debug: print(f"  [Sub-step] Endpoint potential collision")
                
            if solver_guess is not None:
                # Run Newton Solver
                t_curr = solver_guess
                for step_i in range(solver_steps):
                    f_val, f_prime, _, _, _ = evaluate_collision(t_curr)
                    
                    if abs(f_val) < 1e-4:
                        break
                    if abs(f_prime) < 1e-6: 
                        break
                        
                    t_new = t_curr - f_val / f_prime
                    t_new = max(0.0001, min(dt, t_new))
                    
                    if abs(t_new - t_curr) < 1e-5:
                        t_curr = t_new
                        break
                    t_curr = t_new
                
                t_collision = t_curr
                collision_occurred = True
                if debug: print(f"[EVENT] Collision at t={t_collision:.6f} (Flight: {total_flight_time + t_collision:.4f}s)")

            # --- Advance State ---
            step_dt = t_collision if collision_occurred else dt
            
            # Move parameters
            with torch.no_grad():
                for i, p in enumerate(params):
                    p.add_(velocities[i], alpha=step_dt)
            
            # Update Physics State
            self.h = h_0 + v_h0 * step_dt - 0.5 * g * (step_dt**2)
            self.v_h = v_h0 - g * step_dt
            
            total_flight_time += step_dt
            
            if collision_occurred:
                # Handle Reflection & Break
                # Get fresh gradients at impact
                # Note: closure() already calls zero_grad() and backward() internally
                loss_final = closure()
                
                self._reflect_velocity(loss_final, e)
                break # Exit loop, step complete
            
            # If no collision, loop continues to next dt tick

        return loss

    def _reflect_velocity(self, loss_tensor, elasticity):
        """
        Updates internal velocity state based on reflection off loss surface.
        """
        # Re-gather params and velocities since this is a helper
        params = []
        velocities = []
        for grp in self.param_groups:
            for p in grp['params']:
                if p.grad is None: continue
                params.append(p)
                vel = self.state[p]['velocity']
                if vel.device != p.device:
                    vel = vel.to(p.device)
                    self.state[p]['velocity'] = vel
                velocities.append(vel)
                
        grad_norm_sq = 0.0
        for p in params:
            if p.grad is not None:
                grad_norm_sq += p.grad.norm().item() ** 2
        
        grad_dot_v = 0.0
        for i, p in enumerate(params):
            if p.grad is not None:
                grad_dot_v += torch.sum(p.grad * velocities[i]).item()
        
        v_dot_n = -grad_dot_v + self.v_h
        norm_n_sq = grad_norm_sq + 1.0 
        
        factor = (1 + elasticity) * v_dot_n / norm_n_sq
        
        # Update Velocities
        with torch.no_grad():
            for i, p in enumerate(params):
                if p.grad is not None:
                    velocities[i].add_(p.grad, alpha=factor)
                    self.state[p]['velocity'] = velocities[i]
        
        self.v_h -= factor
        
        # Lift slightly to prevent sticking
        self.h += 1e-4

def optimizer_zero_grad(optimizer):
    for group in optimizer.param_groups:
        for p in group['params']:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

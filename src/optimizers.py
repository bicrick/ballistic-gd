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
    def __init__(self, params, lr=1e-3, momentum=0.9, gravity=0.001, dt=1.0, max_air_steps=20, debug=True):
        defaults = dict(lr=lr, momentum=momentum, gravity=gravity, dt=dt, 
                       max_air_steps=max_air_steps, debug=debug)
        super(BallisticOptimizer, self).__init__(params, defaults)
        
        self.h = None
        self.v_h = 0.0
        self.prev_loss = None
        self.flying = False

    def step(self, closure):
        if closure is None:
            raise RuntimeError("BallisticOptimizer requires closure")

        # 1. Get Current Surface Height (Loss)
        loss = closure()
        loss_val = loss.item()
        
        group = self.param_groups[0]
        lr = group['lr']
        mu = group['momentum']
        g = group['gravity']
        dt = group['dt']
        max_air_steps = group['max_air_steps']
        debug = group['debug']
        
        # --- Initialization ---
        if self.h is None:
            self.h = loss_val
            self.prev_loss = loss_val
            # Initialize horizontal velocity (momentum buffer)
            for p in group['params']:
                state = self.state[p]
                if 'velocity' not in state:
                    state['velocity'] = torch.zeros_like(p.data)
            if debug: print(f"[INIT] Ballistic Optimizer at h={self.h:.4f}")
            return loss

        # --- 2. Update Horizontal Velocity (Force Application) ---
        # We only apply gradient forces if we are GROUNDED.
        
        if not self.flying:
            with torch.no_grad():
                for p in group['params']:
                    if p.grad is None: continue
                    d_p = p.grad.data
                    state = self.state[p]
                    
                    buf = state['velocity']
                    # SGD Momentum: v = mu * v - lr * grad
                    buf.mul_(mu).add_(d_p, alpha=-lr)
        
        # --- 3. Physics Simulation Loop (Fast-Forward Flight) ---
        # We run a loop to allow the ball to fly multiple steps in one 'epoch'
        
        steps_simulated = 0
        landed = False
        
        while steps_simulated < max_air_steps:
            steps_simulated += 1
            
            # 3a. Move Parameters (Kinematics)
            # x_new = x + v_horizontal * dt
            with torch.no_grad():
                for p in group['params']:
                    state = self.state[p]
                    p.add_(state['velocity']) 

            # 3b. Predict Vertical Physics (Ballistic Arc)
            # h_pred = h + v_h * dt - 0.5 * g * dt^2
            h_pred = self.h + self.v_h * dt - 0.5 * g * (dt ** 2)
            v_h_pred = self.v_h - g * dt 

            # 3c. Evaluate New Reality (Costly Step)
            loss_new = closure()
            loss_new_val = loss_new.item()
            
            # 3d. Collision Logic
            if h_pred > loss_new_val:
                # [AIRBORNE]
                if not self.flying:
                    if debug: print(f"[TAKEOFF] Ground dropped (L={loss_new_val:.4f} < h={h_pred:.4f})")
                
                self.flying = True
                self.h = h_pred
                self.v_h = v_h_pred
                self.prev_loss = loss_new_val # Track surface
                
                # Continue loop to fly further in this same step!
                # We only break if we hit max_air_steps or land.
                # if debug: print(f"  [FLY] Step {steps_simulated}, h={self.h:.4f}")
                
            else:
                # [GROUNDED / IMPACT]
                if self.flying:
                    if debug: print(f"[LAND] Impact at {loss_new_val:.4f} after {steps_simulated} steps. Resume Rolling.")
                
                self.flying = False
                self.h = loss_new_val
                landed = True
                
                # Update Vertical Velocity to match the slope we just rolled/crashed onto.
                dh = loss_new_val - self.prev_loss
                self.v_h = dh / dt
                self.prev_loss = loss_new_val
                
                # Break loop - we are on ground, need Gradients for next move
                break

            # If we are grounded to start with, we only take ONE step per optimizer step (standard SGD)
            # Unless we immediately take off.
            if not self.flying and not landed:
                 # Standard rolling step complete
                 # Update vertical velocity for the roll
                 dh = loss_new_val - self.prev_loss
                 self.v_h = dh / dt
                 self.prev_loss = loss_new_val
                 break

        return loss_new

def optimizer_zero_grad(optimizer):
    for group in optimizer.param_groups:
        for p in group['params']:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

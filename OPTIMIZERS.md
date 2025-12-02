# Optimizer Documentation

This document provides detailed information about all optimizers available in the Ballistic GD framework.

## Table of Contents
- [Quick Start](#quick-start)
- [Available Optimizers](#available-optimizers)
- [Implementation Status](#implementation-status)
- [Usage Examples](#usage-examples)
- [Adding New Optimizers](#adding-new-optimizers)

---

## Quick Start

To run an experiment with a specific optimizer:

```bash
# Run with Adam
python main.py --optimizer Adam

# List all available optimizers
python main.py --list-optimizers

# Run all implemented optimizers
python main.py --run-all
```

---

## Available Optimizers

### Implemented Optimizers

#### SGD (Stochastic Gradient Descent)
**Status:** ✓ Implemented

**Description:** The fundamental first-order optimization algorithm. Updates parameters in the direction of the negative gradient.

**Update Rule:**
```
θ_t = θ_{t-1} - lr * ∇L(θ_{t-1})
```

**Default Hyperparameters:**
- `lr`: 0.01
- `weight_decay`: 0.0

**Usage:**
```bash
python main.py --optimizer SGD
python main.py --optimizer SGD --lr 0.01
```

---

#### SGD with Momentum
**Status:** ✓ Implemented

**Description:** SGD with momentum accelerates convergence by accumulating a velocity term.

**Update Rule:**
```
v_t = μ * v_{t-1} + ∇L(θ_{t-1})
θ_t = θ_{t-1} - lr * v_t
```

**Default Hyperparameters:**
- `lr`: 0.01
- `momentum`: 0.9
- `dampening`: 0.0
- `weight_decay`: 0.0
- `nesterov`: False

**Usage:**
```bash
python main.py --optimizer SGD_Momentum
```

---

#### Adam (Adaptive Moment Estimation)
**Status:** ✓ Implemented

**Description:** Combines momentum and RMSprop with bias correction. One of the most popular optimizers for deep learning.

**Update Rule:**
```
m_t = β₁ * m_{t-1} + (1 - β₁) * ∇L(θ_{t-1})
v_t = β₂ * v_{t-1} + (1 - β₂) * (∇L(θ_{t-1}))²
m̂_t = m_t / (1 - β₁ᵗ)
v̂_t = v_t / (1 - β₂ᵗ)
θ_t = θ_{t-1} - lr * m̂_t / (√v̂_t + ε)
```

**Default Hyperparameters:**
- `lr`: 0.001
- `betas`: (0.9, 0.999)
- `eps`: 1e-8
- `weight_decay`: 0.0
- `amsgrad`: False

**Usage:**
```bash
python main.py --optimizer Adam
python main.py --optimizer Adam --lr 0.001
```

**Reference:**
Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980.

---

#### Ballistic (Physics-Inspired Optimizer)
**Status:** ✓ Implemented (Custom)

**Description:** A novel physics-inspired optimizer that simulates a ball rolling and flying through the loss landscape with gravity and collision detection. Combines Adam updates with ballistic motion physics.

**Key Features:**
- **Rolling:** Uses Adam updates when on the loss surface
- **Flying:** Simulates ballistic trajectories when the surface drops away
- **Collision Detection:** Uses bisection search to find exact landing points
- **Two-Tier Batching:** Mini-batches for ground updates, subset for collision detection

**Default Hyperparameters:**
- `lr`: 0.001
- `betas`: (0.9, 0.999)
- `eps`: 1e-8
- `momentum`: 0.9
- `gravity`: 0.001
- `dt`: 1.0
- `max_air_steps`: 20
- `max_bisection_iters`: 10
- `collision_tol`: 0.001
- `collision_subset_pct`: 5.0
- `debug`: True

**Usage:**
```bash
python main.py --optimizer Ballistic
python main.py --optimizer Ballistic --collision-pct 10.0
```

**Special Requirements:**
- Requires collision closure for loss evaluation
- Uses a subset of training data for efficient collision detection

---

### Pending Optimizers

The following optimizers are planned for future implementation. Contributions welcome!

#### AdamW (Adam with Weight Decay)
**Status:** ○ Pending

**Description:** Fixes the weight decay implementation in Adam by decoupling it from the gradient update.

**Default Hyperparameters:**
- `lr`: 0.001
- `betas`: (0.9, 0.999)
- `eps`: 1e-8
- `weight_decay`: 0.01

**Reference:**
Loshchilov, I., & Hutter, F. (2017). Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101.

---

#### RMSprop (Root Mean Square Propagation)
**Status:** ○ Pending

**Description:** Adaptive learning rate method that divides the learning rate by an exponentially decaying average of squared gradients.

**Default Hyperparameters:**
- `lr`: 0.01
- `alpha`: 0.99
- `eps`: 1e-8
- `weight_decay`: 0.0
- `momentum`: 0.0
- `centered`: False

---

#### Adadelta
**Status:** ○ Pending

**Description:** Extension of Adagrad that adapts learning rates based on a moving window of gradient updates.

**Default Hyperparameters:**
- `lr`: 1.0
- `rho`: 0.9
- `eps`: 1e-6
- `weight_decay`: 0.0

---

#### Adagrad (Adaptive Gradient)
**Status:** ○ Pending

**Description:** Adapts the learning rate for each parameter based on the historical gradient information.

**Default Hyperparameters:**
- `lr`: 0.01
- `lr_decay`: 0.0
- `weight_decay`: 0.0
- `eps`: 1e-10

---

#### Adamax
**Status:** ○ Pending

**Description:** Variant of Adam based on the infinity norm. Can be more stable than Adam in some cases.

**Default Hyperparameters:**
- `lr`: 0.002
- `betas`: (0.9, 0.999)
- `eps`: 1e-8
- `weight_decay`: 0.0

---

#### Nadam (Nesterov-accelerated Adam)
**Status:** ○ Pending

**Description:** Adam with Nesterov momentum, combining lookahead with adaptive learning rates.

**Default Hyperparameters:**
- `lr`: 0.002
- `betas`: (0.9, 0.999)
- `eps`: 1e-8
- `weight_decay`: 0.0
- `momentum_decay`: 0.004

---

## Implementation Status

| Optimizer | Status | Type | Notes |
|-----------|--------|------|-------|
| SGD | ✓ | Standard | Vanilla gradient descent |
| SGD_Momentum | ✓ | Standard | With momentum term |
| Adam | ✓ | Adaptive | Popular default choice |
| Ballistic | ✓ | Custom | Physics-inspired |
| AdamW | ○ | Adaptive | Better weight decay |
| RMSprop | ○ | Adaptive | Hinton's method |
| Adadelta | ○ | Adaptive | Parameter-free |
| Adagrad | ○ | Adaptive | Rare feature boost |
| Adamax | ○ | Adaptive | Infinity norm variant |
| Nadam | ○ | Adaptive | Nesterov + Adam |

**Legend:**
- ✓ = Implemented
- ○ = Pending implementation

---

## Usage Examples

### Running Single Optimizer

```bash
# Basic usage
python main.py --optimizer Adam

# With custom learning rate
python main.py --optimizer SGD --lr 0.01

# With custom batch size
python main.py --optimizer Adam --batch-size 128
```

### Running Multiple Optimizers

```bash
# Run specific optimizers
python main.py --optimizers Adam SGD SGD_Momentum

# Run all implemented optimizers
python main.py --run-all
```

### Ballistic-Specific Options

```bash
# Run with custom collision detection percentage
python main.py --optimizer Ballistic --collision-pct 10.0

# Run with custom learning rate
python main.py --optimizer Ballistic --lr 0.001 --collision-pct 5.0
```

### Viewing Results

After running experiments, view results with TensorBoard:

```bash
tensorboard --logdir=runs
```

Then open http://localhost:6006 in your browser.

---

## Adding New Optimizers

To implement a new optimizer:

1. **Create a new file** in `src/optimizers/` (e.g., `adamw.py`)
2. **Use the template** at `src/optimizers/_template.py` as a starting point
3. **Implement the optimizer** following PyTorch's Optimizer interface
4. **Register it** using the `@register_optimizer('OptimizerName')` decorator
5. **Update configuration** in `src/config.py`:
   - Add default hyperparameters to `OPTIMIZER_DEFAULTS`
   - Add description to `OPTIMIZER_DESCRIPTIONS`
   - Set status to `'implemented'` in `OPTIMIZER_STATUS`
6. **Update this documentation** with the new optimizer details
7. **Test it:**
   ```bash
   python main.py --optimizer YourOptimizer
   ```

### Example Structure

```python
from torch.optim import Optimizer
from . import register_optimizer

@register_optimizer('MyOptimizer')
class MyOptimizer(Optimizer):
    def __init__(self, params, lr=1e-3, **kwargs):
        defaults = dict(lr=lr, **kwargs)
        super(MyOptimizer, self).__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        # Your optimization logic here
        pass
```

For detailed implementation guidance, see `src/optimizers/_template.py`.

---

## Hyperparameter Tuning Tips

### Learning Rate Selection
- **SGD:** Start with 0.01-0.1
- **Adam/AdamW:** Start with 0.001
- **RMSprop:** Start with 0.01
- Lower learning rates for fine-tuning
- Higher learning rates for exploration

### Momentum
- **SGD Momentum:** 0.9 is a good default
- **Adam beta1:** 0.9 is standard
- **Adam beta2:** 0.999 is standard

### Batch Size
- Smaller batches (32-64): More noise, better generalization
- Larger batches (128-256): Faster training, more stable
- May need to scale learning rate with batch size

### Weight Decay
- Helps prevent overfitting
- Typical values: 1e-4 to 1e-2
- AdamW handles weight decay better than Adam

---

## References

1. **SGD:** Robbins, H., & Monro, S. (1951). A stochastic approximation method.
2. **Momentum:** Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods.
3. **Adam:** Kingma & Ba (2014). Adam: A method for stochastic optimization.
4. **AdamW:** Loshchilov & Hutter (2017). Decoupled weight decay regularization.
5. **RMSprop:** Hinton, G. (2012). Neural networks for machine learning (Coursera).
6. **Adadelta:** Zeiler, M. D. (2012). ADADELTA: An adaptive learning rate method.
7. **Adagrad:** Duchi et al. (2011). Adaptive subgradient methods for online learning.

---

For more information, see the [main README](README.md).


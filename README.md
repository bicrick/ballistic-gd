# Ballistic GD: Optimizer Comparison Framework

A clean, extensible framework for implementing and comparing optimization algorithms on MNIST classification. Features a physics-inspired Ballistic optimizer alongside standard methods.

## Features

- Clean optimizer registry system for easy extensibility
- Implementations of SGD, Adam, and custom Ballistic optimizer
- Framework ready for adding more optimizers (RMSprop, AdamW, etc.)
- Flexible CLI for running single or multiple experiments
- TensorBoard integration for visualization
- Comprehensive documentation and templates

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run a Single Optimizer

```bash
# Run with Adam
python main.py --optimizer Adam

# Run with SGD
python main.py --optimizer SGD --lr 0.01

# Run with Ballistic optimizer
python main.py --optimizer Ballistic --collision-pct 5.0
```

### Run Multiple Optimizers

```bash
# Run specific optimizers
python main.py --optimizers Adam SGD SGD_Momentum

# Run all implemented optimizers
python main.py --run-all
```

### List Available Optimizers

```bash
python main.py --list-optimizers
```

### View Results

After running experiments:

```bash
tensorboard --logdir=runs
```

Then open http://localhost:6006 in your browser to view:
- Training/validation loss curves
- Accuracy over time
- Hyperparameter comparisons
- Convergence speed analysis

## Project Structure

```
ballistic-gd/
├── src/
│   ├── optimizers/           # Optimizer implementations
│   │   ├── __init__.py      # Registry and factory
│   │   ├── base.py          # Base optimizer template
│   │   ├── sgd.py           # SGD implementations
│   │   ├── adam.py          # Adam implementation
│   │   ├── ballistic.py     # Ballistic optimizer (custom)
│   │   └── _template.py     # Template for new optimizers
│   ├── config.py            # Configuration and defaults
│   ├── data.py              # MNIST data loading
│   ├── model.py             # Simple MLP architecture
│   └── train.py             # Training loop with TensorBoard logging
├── main.py                  # CLI entry point
├── OPTIMIZERS.md            # Detailed optimizer documentation
├── README.md                # This file
└── requirements.txt         # Python dependencies
```

## Available Optimizers

### Implemented ✓

| Optimizer | Description | Default LR |
|-----------|-------------|------------|
| **SGD** | Vanilla stochastic gradient descent | 0.01 |
| **SGD_Momentum** | SGD with momentum (μ=0.9) | 0.01 |
| **Adam** | Adaptive moment estimation | 0.001 |
| **Ballistic** | Physics-inspired with collision detection | 0.001 |

### Pending ○

- **AdamW** - Adam with decoupled weight decay
- **RMSprop** - Root mean square propagation
- **Adadelta** - Adaptive learning rate method
- **Adagrad** - Adaptive gradient algorithm
- **Adamax** - Adam variant with infinity norm
- **Nadam** - Nesterov-accelerated Adam

See [OPTIMIZERS.md](OPTIMIZERS.md) for detailed documentation.

## CLI Reference

### Basic Usage

```bash
python main.py [OPTIONS]
```

### Options

| Option | Description | Example |
|--------|-------------|---------|
| `--optimizer NAME` | Run single optimizer | `--optimizer Adam` |
| `--optimizers NAME [NAME ...]` | Run multiple optimizers | `--optimizers Adam SGD` |
| `--run-all` | Run all implemented optimizers | `--run-all` |
| `--list-optimizers` | List available optimizers | `--list-optimizers` |
| `--lr FLOAT` | Override learning rate | `--lr 0.001` |
| `--batch-size INT` | Set batch size (default: 64) | `--batch-size 128` |
| `--collision-pct FLOAT` | Collision data % (Ballistic only) | `--collision-pct 10.0` |

### Examples

```bash
# Run Adam with custom learning rate
python main.py --optimizer Adam --lr 0.0005

# Run multiple optimizers with larger batch size
python main.py --optimizers Adam SGD --batch-size 128

# Run Ballistic with 10% collision data
python main.py --optimizer Ballistic --collision-pct 10.0

# Compare all implemented optimizers
python main.py --run-all

# Get help
python main.py --help
```

## Adding New Optimizers

### Step 1: Create Optimizer File

Create a new file in `src/optimizers/` (e.g., `adamw.py`):

```python
from torch.optim import Optimizer
from . import register_optimizer

@register_optimizer('AdamW')
class AdamWOptimizer(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), 
                 eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(AdamWOptimizer, self).__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        # Implementation here
        pass
```

### Step 2: Update Configuration

Add to `src/config.py`:

```python
OPTIMIZER_DEFAULTS['AdamW'] = {
    'lr': 1e-3,
    'betas': (0.9, 0.999),
    'eps': 1e-8,
    'weight_decay': 0.01,
}

OPTIMIZER_DESCRIPTIONS['AdamW'] = 'Adam with decoupled weight decay'
OPTIMIZER_STATUS['AdamW'] = 'implemented'
```

### Step 3: Import in Registry

Add import to `src/optimizers/__init__.py`:

```python
from .adamw import AdamWOptimizer
```

### Step 4: Test

```bash
python main.py --optimizer AdamW
```

See `src/optimizers/_template.py` for a complete template with detailed comments.

## Training Configuration

Default settings (configurable in `src/config.py`):

- **Max Epochs:** 50
- **Batch Size:** 64
- **Early Stopping:** 99.95% training accuracy
- **Model:** Simple MLP (784 → 128 → 64 → 10)
- **Dataset:** MNIST

## The Ballistic Optimizer

A novel physics-inspired optimizer that simulates a ball rolling through the loss landscape:

- **Rolling Phase:** Uses Adam updates when on the surface
- **Flying Phase:** Ballistic motion with gravity when surface drops
- **Collision Detection:** Bisection search for precise landing
- **Efficient:** Uses data subset for collision checks

```bash
# Run with default settings (5% collision data)
python main.py --optimizer Ballistic

# Run with more collision data for accuracy
python main.py --optimizer Ballistic --collision-pct 10.0

# Run with less collision data for speed
python main.py --optimizer Ballistic --collision-pct 2.0
```

## TensorBoard Metrics

The framework logs:

- **Training Loss** - Per epoch
- **Training Accuracy** - Per epoch
- **Validation Loss** - Per epoch
- **Validation Accuracy** - Per epoch
- **Gradient Norms** - For debugging
- **Time Elapsed** - Training time
- **Hyperparameters** - All optimizer settings

## Requirements

- Python 3.7+
- PyTorch
- torchvision
- tensorboard
- tqdm
- numpy

See `requirements.txt` for specific versions.

## Development

### Running Tests

```bash
# Test single optimizer
python main.py --optimizer SGD

# Test all optimizers
python main.py --run-all
```

### Code Structure

- **Registry Pattern:** Automatic optimizer discovery
- **Factory Pattern:** Consistent instantiation
- **Template System:** Easy to add new optimizers
- **Configuration-Driven:** Central hyperparameter management

## Future Work

1. Implement remaining standard optimizers (AdamW, RMSprop, etc.)
2. Add learning rate schedulers
3. Support for other datasets (CIFAR-10, etc.)
4. Custom visualization dashboard
5. Hyperparameter search utilities
6. Distributed training support

## Contributing

To contribute a new optimizer:

1. Use the template in `src/optimizers/_template.py`
2. Follow the existing code style
3. Add tests and documentation
4. Update `OPTIMIZERS.md`
5. Submit a pull request

## License

MIT License

## Acknowledgments

- Physics-inspired optimization concepts
- PyTorch optimizer interface
- MNIST dataset from Yann LeCun

---

For detailed optimizer documentation, see [OPTIMIZERS.md](OPTIMIZERS.md).


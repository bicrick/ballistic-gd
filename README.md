# Ballistic GD: Optimizer Comparison Framework

A clean, extensible framework for implementing and comparing optimization algorithms on MNIST and CIFAR-10 classification. Features a physics-inspired Ballistic optimizer alongside standard methods.

## Repository Image

The repository header image visualizes the Ballistic optimizer concept: a ball in ballistic flight through a loss landscape. The image generation prompt can be found in [`docs/image_generation_prompt.md`](docs/image_generation_prompt.md).

## Features

- Clean optimizer registry system for easy extensibility
- 10 implemented optimizers including SGD, Adam, AdamW, Lion, Muon, and custom Ballistic
- Support for MNIST and CIFAR-10 datasets
- Flexible CLI for running single or multiple experiments
- TensorBoard integration for visualization
- Early stopping based on validation accuracy

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run a Single Optimizer

```bash
# Run with Adam on MNIST (default)
python main.py --optimizer Adam

# Run with SGD on CIFAR-10
python main.py --optimizer SGD --dataset cifar10

# Run with Ballistic optimizer
python main.py --optimizer Ballistic --collision-pct 5.0
```

### Run Multiple Optimizers

```bash
# Run specific optimizers
python main.py --optimizers Adam SGD SGD_Momentum

# Run all implemented optimizers
python main.py --run-all

# Compare optimizers on CIFAR-10
python main.py --optimizers Adam Ballistic SGD_Momentum --dataset cifar10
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
│   │   ├── adamw.py         # AdamW implementation
│   │   ├── rmsprop.py       # RMSprop implementation
│   │   ├── adagrad.py       # AdaGrad implementation
│   │   ├── nadam.py         # Nadam implementation
│   │   ├── lion.py          # Lion optimizer (Google 2023)
│   │   ├── muon.py          # Muon optimizer
│   │   ├── ballistic.py     # Ballistic optimizer (custom)
│   │   └── _template.py     # Template for new optimizers
│   ├── config.py            # Configuration and defaults
│   ├── data.py              # MNIST/CIFAR-10 data loading
│   ├── model.py             # Simple MLP architecture
│   └── train.py             # Training loop with TensorBoard logging
├── main.py                  # CLI entry point
├── compare_optimizers.py    # Batch comparison script
├── docs/                    # Documentation
│   └── image_generation_prompt.md  # Prompt for generating repo header image
├── OPTIMIZERS.md            # Detailed optimizer documentation
├── README.md                # This file
└── requirements.txt         # Python dependencies
```

## Available Optimizers

### Implemented

| Optimizer | Description | Default LR |
|-----------|-------------|------------|
| **SGD** | Vanilla stochastic gradient descent | 0.01 |
| **SGD_Momentum** | SGD with momentum (0.9) | 0.01 |
| **Adam** | Adaptive moment estimation | 0.001 |
| **AdamW** | Adam with decoupled weight decay | 0.001 |
| **RMSprop** | Root mean square propagation | 0.01 |
| **AdaGrad** | Adaptive gradient algorithm | 0.01 |
| **Nadam** | Nesterov-accelerated Adam | 0.002 |
| **Lion** | EvoLved Sign Momentum (Google 2023) | 0.0001 |
| **Muon** | Orthogonalized gradient descent | 0.02 |
| **Ballistic** | Physics-inspired with collision detection | 0.01 |

### Pending

- **Adadelta** - Adaptive learning rate method
- **Adamax** - Adam variant with infinity norm

See [OPTIMIZERS.md](OPTIMIZERS.md) for detailed documentation.

## Supported Datasets

| Dataset | Input Size | Classes | Description |
|---------|------------|---------|-------------|
| **MNIST** | 784 (28x28x1) | 10 | Handwritten digit recognition |
| **CIFAR-10** | 3072 (32x32x3) | 10 | Object recognition (color images) |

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
| `--dataset {mnist,cifar10}` | Select dataset (default: mnist) | `--dataset cifar10` |
| `--lr FLOAT` | Override learning rate | `--lr 0.001` |
| `--batch-size INT` | Set batch size (default: 64) | `--batch-size 128` |
| `--collision-pct FLOAT` | Collision data % (Ballistic only) | `--collision-pct 10.0` |

### Examples

```bash
# Run Adam with custom learning rate
python main.py --optimizer Adam --lr 0.0005

# Run on CIFAR-10 dataset
python main.py --optimizer Adam --dataset cifar10

# Run multiple optimizers with larger batch size
python main.py --optimizers Adam SGD --batch-size 128

# Run Ballistic with 10% collision data
python main.py --optimizer Ballistic --collision-pct 10.0

# Compare all implemented optimizers on CIFAR-10
python main.py --run-all --dataset cifar10

# Get help
python main.py --help
```

## Adding New Optimizers

### Step 1: Create Optimizer File

Create a new file in `src/optimizers/` (e.g., `adadelta.py`):

```python
from torch.optim import Optimizer
from . import register_optimizer

@register_optimizer('Adadelta')
class AdadeltaOptimizer(Optimizer):
    def __init__(self, params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.0):
        defaults = dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay)
        super(AdadeltaOptimizer, self).__init__(params, defaults)
    
    @torch.no_grad()
    def step(self, closure=None):
        # Implementation here
        pass
```

### Step 2: Update Configuration

Add to `src/config.py`:

```python
OPTIMIZER_DEFAULTS['Adadelta'] = {
    'lr': 1.0,
    'rho': 0.9,
    'eps': 1e-6,
    'weight_decay': 0.0,
}

OPTIMIZER_DESCRIPTIONS['Adadelta'] = 'Adaptive delta - Extension of Adagrad'
OPTIMIZER_STATUS['Adadelta'] = 'implemented'
```

### Step 3: Import in Registry

Add import to `src/optimizers/__init__.py`:

```python
from .adadelta import AdadeltaOptimizer
```

### Step 4: Test

```bash
python main.py --optimizer Adadelta
```

See `src/optimizers/_template.py` for a complete template with detailed comments.

## Training Configuration

Default settings (configurable in `src/config.py`):

- **Max Epochs:** 30
- **Batch Size:** 64
- **Early Stopping:** 7 epochs without validation improvement
- **Model:** Simple MLP (input -> 128 -> 64 -> 10)
- **Datasets:** MNIST (default), CIFAR-10

## The Ballistic Optimizer

A novel physics-inspired optimizer that simulates a ball rolling through the loss landscape:

- **Rolling Phase:** Uses SGD with momentum when grounded on the surface
- **Flying Phase:** Ballistic motion with gravity when trajectory exceeds surface
- **Collision Detection:** Finds precise landing point on loss surface
- **Restitution:** Configurable bounce coefficient for elastic/inelastic landings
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

- **Training Loss** - Per epoch and per step
- **Training Accuracy** - Per epoch
- **Validation Loss** - Per epoch
- **Validation Accuracy** - Per epoch
- **Gradient Norms** - For debugging
- **Time Elapsed** - Training time
- **Hyperparameters** - All optimizer settings
- **Ballistic Stats** - Flights, takeoffs, air steps (for Ballistic optimizer)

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

## License

MIT License

## Acknowledgments

- Physics-inspired optimization concepts
- PyTorch optimizer interface
- MNIST dataset from Yann LeCun
- CIFAR-10 dataset from Alex Krizhevsky

---

For detailed optimizer documentation, see [OPTIMIZERS.md](OPTIMIZERS.md).

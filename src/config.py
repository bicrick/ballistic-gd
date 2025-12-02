"""
Configuration file containing default hyperparameters and settings for all optimizers.

This module centralizes all configuration to make it easy to adjust defaults
without modifying individual optimizer implementations or training code.
"""

# Training Configuration
TRAINING_CONFIG = {
    'max_epochs': 30,
    'batch_size': 64,
    'early_stop_patience': 7,  # Stop if no validation improvement for this many epochs
    'dataset': 'mnist',  # 'mnist' or 'cifar10'
}

# Dataset-specific configurations
DATASET_CONFIG = {
    'mnist': {
        'input_size': 784,   # 28 * 28 * 1
        'num_classes': 10,
        'description': 'Handwritten digit recognition (28x28 grayscale)',
    },
    'cifar10': {
        'input_size': 3072,  # 32 * 32 * 3
        'num_classes': 10,
        'description': 'Object recognition (32x32 color images)',
    },
}

# Default hyperparameters for each optimizer
# These can be overridden when instantiating optimizers
OPTIMIZER_DEFAULTS = {
    'SGD': {
        'lr': 0.01,
        'momentum': 0.0,
        'dampening': 0.0,
        'weight_decay': 0.0,
        'nesterov': False,
    },
    
    'SGD_Momentum': {
        'lr': 0.01,
        'momentum': 0.9,
        'dampening': 0.0,
        'weight_decay': 0.0,
        'nesterov': False,
    },
    
    'Adam': {
        'lr': 1e-3,
        'betas': (0.9, 0.999),
        'eps': 1e-8,
        'weight_decay': 0.0,
        'amsgrad': False,
    },
    
    'AdamW': {
        'lr': 1e-3,
        'betas': (0.9, 0.999),
        'eps': 1e-8,
        'weight_decay': 0.01,
    },
    
    'RMSprop': {
        'lr': 1e-2,
        'alpha': 0.99,
        'eps': 1e-8,
        'weight_decay': 0.0,
        'momentum': 0.0,
        'centered': False,
    },
    
    'Adadelta': {
        'lr': 1.0,
        'rho': 0.9,
        'eps': 1e-6,
        'weight_decay': 0.0,
    },
    
    'AdaGrad': {
        'lr': 1e-2,
        'lr_decay': 0.0,
        'weight_decay': 0.0,
        'eps': 1e-10,
    },
    
    'Adamax': {
        'lr': 2e-3,
        'betas': (0.9, 0.999),
        'eps': 1e-8,
        'weight_decay': 0.0,
    },
    
    'Nadam': {
        'lr': 2e-3,
        'betas': (0.9, 0.999),
        'eps': 1e-8,
        'weight_decay': 0.0,
        'momentum_decay': 4e-3,
    },
    
    'Ballistic': {
        'lr': 0.01,  # Conservative SGD learning rate to avoid divergence
        'momentum': 0.9,  # Physically meaningful momentum
        'gravity': 0.001,
        'dt': 1.0,
        'max_air_steps': 20,
        'collision_tol': 1e-3,
        'collision_subset_pct': 5.0,
        'restitution': 0.0,  # Coefficient of restitution (0=inelastic, 1=elastic)
        'debug': True,
    },
    
    'Lion': {
        'lr': 1e-4,  # 10x smaller than Adam
        'betas': (0.9, 0.99),
        'weight_decay': 0.01,
    },
    
    'Muon': {
        'lr': 0.02,
        'momentum': 0.95,
        'weight_decay': 0.01,
        'ns_steps': 5,  # Newton-Schulz iterations
    },
}

# Optimizer descriptions for documentation
OPTIMIZER_DESCRIPTIONS = {
    'SGD': 'Stochastic Gradient Descent - The fundamental first-order optimization algorithm',
    'SGD_Momentum': 'SGD with Momentum - Accelerates SGD by adding a velocity term',
    'Adam': 'Adaptive Moment Estimation - Combines momentum and RMSprop with bias correction',
    'AdamW': 'Adam with decoupled Weight decay - Fixes weight decay in Adam',
    'RMSprop': 'Root Mean Square Propagation - Adaptive learning rate method',
    'Adadelta': 'Adaptive delta - Extension of Adagrad with adaptive learning rates',
    'AdaGrad': 'Adaptive Gradient - Adapts learning rate based on parameter frequency',
    'Adamax': 'Adam with infinity norm - Adam variant using infinity norm',
    'Nadam': 'Nesterov-accelerated Adam - Adam with Nesterov momentum',
    'Ballistic': 'Ballistic SGD with Momentum - Physics-inspired optimizer with rolling and flight dynamics',
    'Lion': 'EvoLved Sign Momentum - Google 2023, memory-efficient sign-based optimizer',
    'Muon': 'Orthogonalized Gradient Descent - Newton-Schulz gradient orthogonalization',
}

# Implementation status
OPTIMIZER_STATUS = {
    'SGD': 'implemented',
    'SGD_Momentum': 'implemented',
    'Adam': 'implemented',
    'AdamW': 'implemented',
    'RMSprop': 'implemented',
    'Adadelta': 'pending',
    'AdaGrad': 'implemented',
    'Adamax': 'pending',
    'Nadam': 'implemented',
    'Ballistic': 'implemented',
    'Lion': 'implemented',
    'Muon': 'implemented',
}

# Optimizers that require special handling
SPECIAL_OPTIMIZERS = {
    'Ballistic': {
        'requires_collision_closure': True,
        'requires_collision_data': True,
    }
}


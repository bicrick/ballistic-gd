"""
Main entry point for running optimizer experiments on MNIST and CIFAR-10.

This module provides a flexible CLI for running experiments with different optimizers.
"""

import argparse

# Lazy imports - only load heavy dependencies when needed
def _lazy_imports():
    """Import heavy dependencies only when actually running experiments."""
    global torch, get_dataloaders, get_collision_subset, get_dataset_config, SimpleMLP, train_experiment
    import torch as _torch
    from src.data import get_dataloaders as _get_dataloaders, get_collision_subset as _get_collision_subset, get_dataset_config as _get_dataset_config
    from src.model import SimpleMLP as _SimpleMLP
    from src.train import train_experiment as _train_experiment
    torch = _torch
    get_dataloaders = _get_dataloaders
    get_collision_subset = _get_collision_subset
    get_dataset_config = _get_dataset_config
    SimpleMLP = _SimpleMLP
    train_experiment = _train_experiment

# Light imports for CLI
from src.optimizers import (
    get_optimizer, 
    list_available_optimizers, 
    list_implemented_optimizers,
    print_optimizer_info
)
from src.config import TRAINING_CONFIG, SPECIAL_OPTIMIZERS, DATASET_CONFIG


def get_device():
    """Detect and return the best available device."""
    import torch
    if torch.backends.mps.is_available():
        print("Using MPS (Apple Silicon) acceleration")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Using CUDA acceleration")
        return torch.device("cuda")
    else:
        print("Using CPU")
        return torch.device("cpu")


def run_experiment(optimizer_name, device, batch_size=None, lr=None, collision_pct=None, dataset=None, **optimizer_kwargs):
    """
    Run a single experiment with the specified optimizer.
    
    Args:
        optimizer_name (str): Name of the optimizer to use
        device: PyTorch device to run on
        batch_size (int, optional): Batch size override
        lr (float, optional): Learning rate override
        collision_pct (float, optional): Collision detection subset percentage (for Ballistic)
        dataset (str, optional): Dataset to use ('mnist' or 'cifar10')
        **optimizer_kwargs: Additional optimizer-specific hyperparameters
    """
    # Lazy load heavy dependencies
    _lazy_imports()
    
    # Get training config
    max_epochs = TRAINING_CONFIG['max_epochs']
    default_batch_size = TRAINING_CONFIG['batch_size']
    batch_size = batch_size or default_batch_size
    dataset = dataset or TRAINING_CONFIG.get('dataset', 'mnist')
    
    # Get dataset-specific config
    ds_config = get_dataset_config(dataset)
    input_size = ds_config['input_size']
    num_classes = ds_config['num_classes']
    
    print(f"\n{'='*80}")
    print(f"Experiment: {optimizer_name}")
    print(f"Dataset: {dataset.upper()} (input_size={input_size}, classes={num_classes})")
    print(f"{'='*80}")
    
    # Create data loaders
    train_loader, test_loader = get_dataloaders(batch_size=batch_size, dataset=dataset)
    
    # Create model with correct input size for the dataset
    model = SimpleMLP(input_size=input_size, output_size=num_classes)
    
    # Prepare optimizer kwargs
    opt_kwargs = {}
    if lr is not None:
        opt_kwargs['lr'] = lr
    opt_kwargs.update(optimizer_kwargs)
    
    # Check if optimizer needs special handling
    collision_data = None
    special_config = SPECIAL_OPTIMIZERS.get(optimizer_name, {})
    
    if special_config.get('requires_collision_data', False):
        # Load collision detection subset for Ballistic optimizer
        collision_pct = collision_pct or 5.0
        print(f"Loading {collision_pct}% of training data for collision detection...")
        collision_data = get_collision_subset(subset_pct=collision_pct, dataset=dataset)
        print(f"Collision data loaded: {collision_data[0].shape}")
        opt_kwargs['collision_subset_pct'] = collision_pct
    
    # Create optimizer
    try:
        optimizer = get_optimizer(optimizer_name, model.parameters(), **opt_kwargs)
    except ValueError as e:
        print(f"Error: {e}")
        return
    
    # Prepare hyperparameters for logging
    hparams = {
        'optimizer': optimizer_name,
        'dataset': dataset,
        'batch_size': batch_size,
        'max_epochs': max_epochs,
    }
    
    # Add optimizer hyperparameters to hparams
    for group in optimizer.param_groups:
        for key, value in group.items():
            if key != 'params':
                # Convert tuples to strings for TensorBoard compatibility
                if isinstance(value, tuple):
                    value = str(value)
                hparams[key] = value
        break  # Just use first param group
    
    # Add collision info if applicable
    if collision_data is not None:
        hparams['collision_pct'] = collision_pct
        hparams['collision_samples'] = collision_data[0].shape[0]
    
    # Get early stopping config
    early_stop_patience = TRAINING_CONFIG.get('early_stop_patience', 7)
    
    # Run training
    results = train_experiment(
        experiment_name=optimizer_name,
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=max_epochs,
        device=device,
        collision_data=collision_data,
        patience=early_stop_patience,
        hparams=hparams
    )
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run optimizer experiments on MNIST or CIFAR-10 dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run a single optimizer
  python main.py --optimizer Adam
  
  # Run multiple optimizers
  python main.py --optimizers Adam SGD Ballistic
  
  # Run all implemented optimizers
  python main.py --run-all
  
  # Run on CIFAR-10 dataset
  python main.py --optimizer Adam --dataset cifar10
  
  # List available optimizers
  python main.py --list-optimizers
  
  # Run with custom learning rate
  python main.py --optimizer Adam --lr 0.001
  
  # Run Ballistic with custom collision percentage
  python main.py --optimizer Ballistic --collision-pct 10.0
  
  # Run multiple optimizers with custom batch size
  python main.py --optimizers Adam SGD --batch-size 128
        """
    )
    
    # Optimizer selection arguments
    optimizer_group = parser.add_mutually_exclusive_group()
    optimizer_group.add_argument(
        '--optimizer', 
        type=str,
        help='Single optimizer to run'
    )
    optimizer_group.add_argument(
        '--optimizers', 
        type=str, 
        nargs='+',
        help='List of optimizers to run'
    )
    optimizer_group.add_argument(
        '--run-all', 
        action='store_true',
        help='Run all implemented optimizers'
    )
    optimizer_group.add_argument(
        '--list-optimizers', 
        action='store_true',
        help='List all available optimizers and exit'
    )
    
    # Training configuration arguments
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['mnist', 'cifar10'],
        default=TRAINING_CONFIG.get('dataset', 'mnist'),
        help=f'Dataset to use (default: {TRAINING_CONFIG.get("dataset", "mnist")})'
    )
    parser.add_argument(
        '--batch-size', 
        type=int,
        help=f'Batch size for training (default: {TRAINING_CONFIG["batch_size"]})'
    )
    parser.add_argument(
        '--lr', 
        type=float,
        help='Learning rate (overrides optimizer default)'
    )
    
    # Ballistic-specific arguments
    parser.add_argument(
        '--collision-pct', 
        type=float,
        help='Percentage of training data for collision detection (Ballistic only, default: 5.0)'
    )
    
    args = parser.parse_args()
    
    # Handle --list-optimizers
    if args.list_optimizers:
        print_optimizer_info()
        return
    
    # Determine which optimizers to run
    optimizers_to_run = []
    
    if args.run_all:
        optimizers_to_run = list_implemented_optimizers()
        if not optimizers_to_run:
            print("No implemented optimizers found!")
            return
        print(f"Running all implemented optimizers: {optimizers_to_run}")
    elif args.optimizer:
        optimizers_to_run = [args.optimizer]
    elif args.optimizers:
        optimizers_to_run = args.optimizers
    else:
        # No arguments provided - show help
        parser.print_help()
        print("\n" + "="*80)
        print("Available Optimizers:")
        print("="*80)
        print_optimizer_info()
        return
    
    # Get device
    device = get_device()
    
    # Run experiments
    for optimizer_name in optimizers_to_run:
        try:
            run_experiment(
                optimizer_name=optimizer_name,
                device=device,
                batch_size=args.batch_size,
                lr=args.lr,
                collision_pct=args.collision_pct,
                dataset=args.dataset
            )
        except Exception as e:
            print(f"\nError running experiment with {optimizer_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*80)
    print("All experiments completed!")
    print("="*80)
    print("\nTo view results, run:")
    print("  tensorboard --logdir=runs")
    print("\nThen open http://localhost:6006 in your browser")


if __name__ == "__main__":
    main()

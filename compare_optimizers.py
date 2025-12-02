"""
Compare multiple optimizers performance.

This script runs optimizers head-to-head and compares their convergence
speed, final accuracy, and training time.

Default comparison:
- SGD+Momentum: Baseline with momentum (same physics as Ballistic when grounded)
- Ballistic: SGD+Momentum + flight capability
- Adam: Adaptive learning rate reference

Extended comparison with new optimizers:
- RMSprop: Classic adaptive learning rate method
- AdamW: Modern Adam with decoupled weight decay
- Nadam: Nesterov-accelerated Adam
- AdaGrad: Foundational adaptive gradient method
"""

import time
import argparse
import os
from pathlib import Path
from main import run_experiment, get_device


def format_time(seconds):
    """Format seconds into a readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


def load_existing_results(optimizer_name):
    """
    Check if results already exist for this optimizer and load them.
    
    Args:
        optimizer_name: Name of the optimizer
        
    Returns:
        dict or None: Results dictionary if found, None otherwise
    """
    runs_dir = Path('runs') / optimizer_name
    
    if not runs_dir.exists():
        return None
    
    # Find the most recent run directory
    run_dirs = sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    
    if not run_dirs:
        return None
    
    # Try to load results from TensorBoard event files
    try:
        from tensorboard.backend.event_processing import event_accumulator
        
        latest_run = run_dirs[0]
        ea = event_accumulator.EventAccumulator(str(latest_run))
        ea.Reload()
        
        # Extract metrics from the run
        results = {}
        
        # Get scalar tags
        tags = ea.Tags()
        
        # Try to get final values from common metric names
        if 'hparam/final_train_acc' in tags.get('scalars', []):
            results['final_train_acc'] = ea.Scalars('hparam/final_train_acc')[-1].value
        if 'hparam/final_test_acc' in tags.get('scalars', []):
            results['final_test_acc'] = ea.Scalars('hparam/final_test_acc')[-1].value
        if 'hparam/final_train_loss' in tags.get('scalars', []):
            results['final_train_loss'] = ea.Scalars('hparam/final_train_loss')[-1].value
        if 'hparam/final_test_loss' in tags.get('scalars', []):
            results['final_test_loss'] = ea.Scalars('hparam/final_test_loss')[-1].value
        if 'hparam/epochs_completed' in tags.get('scalars', []):
            results['epochs_completed'] = int(ea.Scalars('hparam/epochs_completed')[-1].value)
        if 'hparam/total_time_sec' in tags.get('scalars', []):
            results['total_time'] = ea.Scalars('hparam/total_time_sec')[-1].value
        
        # Get best test accuracy from the test accuracy series
        if 'Accuracy/Test' in tags.get('scalars', []):
            test_accs = ea.Scalars('Accuracy/Test')
            results['best_test_acc'] = max(event.value for event in test_accs)
        
        # If we got all required metrics, return the results
        if all(key in results for key in ['final_test_acc', 'epochs_completed', 'total_time']):
            print(f"  Found existing results for {optimizer_name} in {latest_run.name}")
            return results
        
    except ImportError:
        # TensorBoard not available, skip loading
        pass
    except Exception as e:
        # If there's any error loading, just return None and retrain
        print(f"  Could not load existing results for {optimizer_name}: {e}")
        pass
    
    return None


def print_comparison(results, optimizer_names):
    """Print a formatted comparison of results."""
    print("\n" + "="*100)
    print("COMPARISON RESULTS")
    print("="*100)
    print()
    
    # Prepare display names (shorten if needed)
    display_names = {
        'SGD_Momentum': 'SGD+Mom',
        'Ballistic': 'Ballistic',
        'Adam': 'Adam',
        'AdamW': 'AdamW',
        'RMSprop': 'RMSprop',
        'Nadam': 'Nadam',
        'AdaGrad': 'AdaGrad',
        'SGD': 'SGD',
    }
    
    # Calculate column width based on number of optimizers
    col_width = max(12, min(15, (100 - 40) // (len(optimizer_names) + 1)))
    
    # Header
    header = f"{'Metric':<37}"
    for opt in optimizer_names:
        header += f"{display_names.get(opt, opt):>{col_width}}"
    header += f"{'Winner':>15}"
    print(header)
    print("-" * 100)
    
    # Metrics to compare
    metrics = [
        ('Final Test Accuracy (%)', 'final_test_acc', 'max', lambda x: f"{x:.2f}%"),
        ('Best Test Accuracy (%)', 'best_test_acc', 'max', lambda x: f"{x:.2f}%"),
        ('Total Time', 'total_time', 'min', format_time),
        ('Epochs to Convergence', 'epochs_completed', 'min', lambda x: f"{x}"),
        ('Time per Epoch', None, 'min', format_time),  # Computed
        ('Final Train Accuracy (%)', 'final_train_acc', None, lambda x: f"{x:.2f}%"),  # No winner
    ]
    
    for metric_name, metric_key, winner_type, formatter in metrics:
        line = f"{metric_name:<37}"
        values = []
        
        for opt in optimizer_names:
            opt_results = results.get(opt, {})
            
            if metric_key == 'total_time':
                val = opt_results.get('total_time', 0)
            elif metric_key == 'epochs_completed':
                val = opt_results.get('epochs_completed', 0)
            elif metric_key is None and metric_name == 'Time per Epoch':
                # Computed metric
                total = opt_results.get('total_time', 0)
                epochs = opt_results.get('epochs_completed', 1)
                val = total / epochs if epochs > 0 else 0
            elif metric_key:
                val = opt_results.get(metric_key, 0)
            else:
                val = 0
                
            values.append((opt, val))
            line += f"{formatter(val):>{col_width}}"
        
        # Determine winner
        if winner_type == 'max':
            winner_opt, winner_val = max(values, key=lambda x: x[1])
        elif winner_type == 'min':
            winner_opt, winner_val = min(values, key=lambda x: x[1] if x[1] > 0 else float('inf'))
        else:
            winner_opt = ''
        
        if winner_opt:
            line += f"{display_names.get(winner_opt, winner_opt):>15}"
        
        print(line)
    
    print("-" * 100)
    print()
    
    # Summary - find overall winners
    all_test_acc = [(opt, results.get(opt, {}).get('best_test_acc', 0)) for opt in optimizer_names]
    all_times = [(opt, results.get(opt, {}).get('total_time', 0)) for opt in optimizer_names]
    
    best_acc_name, best_acc_val = max(all_test_acc, key=lambda x: x[1])
    best_time_name, best_time_val = min(all_times, key=lambda x: x[1] if x[1] > 0 else float('inf'))
    
    print(f"Best Accuracy: {best_acc_name} ({best_acc_val:.2f}%)")
    print(f"Fastest: {best_time_name} ({format_time(best_time_val)})")
    
    # Key insight: Does Ballistic beat SGD+Momentum (its grounded equivalent)?
    if 'Ballistic' in results and 'SGD_Momentum' in results:
        ball_best = results['Ballistic'].get('best_test_acc', 0)
        ball_time = results['Ballistic'].get('total_time', 0)
        sgd_best = results['SGD_Momentum'].get('best_test_acc', 0)
        sgd_time = results['SGD_Momentum'].get('total_time', 0)
        
        print()
        if ball_best > sgd_best and ball_time <= sgd_time:
            print("Ballistic WINS vs SGD+Momentum: Better accuracy and equal/faster speed!")
            print("The flight mechanism provides a clear advantage.")
        elif ball_best > sgd_best:
            print("Ballistic vs SGD+Momentum: Better accuracy but slower")
            print("Flight helps, but at computational cost.")
        elif ball_time < sgd_time:
            print("Ballistic vs SGD+Momentum: Similar accuracy but faster")
            print("Flight mechanism speeds up convergence.")
        else:
            print("Ballistic vs SGD+Momentum: No clear advantage")
            print("Flight mechanism doesn't provide measurable benefit.")
    
    print("="*100)
    print()


def compare_optimizers(optimizer_names=None, force_retrain=False):
    """Run optimizers and compare results.
    
    Args:
        optimizer_names: List of optimizer names to compare. 
                        Defaults to ['SGD_Momentum', 'Ballistic', 'Adam']
        force_retrain: If True, retrain even if results exist. Default: False
    """
    device = get_device()
    
    if optimizer_names is None:
        optimizer_names = ['SGD_Momentum', 'Ballistic', 'Adam']
    
    results = {}
    
    for opt_name in optimizer_names:
        print(f"\n{'='*80}")
        print(f"Checking {opt_name}")
        print(f"{'='*80}\n")
        
        # Check if results already exist (unless force_retrain is True)
        if not force_retrain:
            existing_results = load_existing_results(opt_name)
            if existing_results is not None:
                results[opt_name] = existing_results
                print(f"  Using existing results (run time: {format_time(existing_results['total_time'])})")
                continue
        
        # No existing results found, or force_retrain is True - run the experiment
        print(f"  Running new training session...")
        start = time.time()
        try:
            result = run_experiment(opt_name, device)
            if result is not None:
                results[opt_name] = result
                elapsed = time.time() - start
                print(f"\n{opt_name} completed in {format_time(elapsed)}")
            else:
                print(f"\nWarning: {opt_name} returned no results")
        except Exception as e:
            print(f"\nError running {opt_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print comparison
    if len(results) >= 2:
        print_comparison(results, optimizer_names)
    elif len(results) == 1:
        print("\nOnly one optimizer completed successfully:")
        for opt_name, result in results.items():
            print(f"\n{opt_name}:")
            for key, value in result.items():
                print(f"  {key}: {value}")
    else:
        print("\nCould not complete comparison - no optimizers ran successfully")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare optimizer performance on MNIST')
    parser.add_argument('--optimizers', nargs='+', 
                       default=['SGD_Momentum', 'Ballistic', 'Adam'],
                       help='List of optimizers to compare (default: SGD_Momentum Ballistic Adam). '
                            'Available: SGD, SGD_Momentum, Adam, AdamW, RMSprop, Nadam, AdaGrad, Ballistic')
    parser.add_argument('--all', action='store_true',
                       help='Compare all implemented optimizers')
    parser.add_argument('--force-retrain', action='store_true',
                       help='Force retraining even if results already exist')
    
    args = parser.parse_args()
    
    # If --all flag is set, use all implemented optimizers
    if args.all:
        from src.optimizers import list_available_optimizers
        optimizer_names = list_available_optimizers()
        print(f"\nRunning ALL implemented optimizers: {', '.join(optimizer_names)}\n")
    else:
        optimizer_names = args.optimizers
    
    print("="*100)
    print(f"OPTIMIZER COMPARISON: {' vs '.join(optimizer_names)}")
    print("="*100)
    print(f"\nThis script will check {len(optimizer_names)} optimizers with the same configuration")
    print("and compare their performance.")
    if not args.force_retrain:
        print("Existing results will be reused if available.")
    else:
        print("Force retrain mode: all optimizers will be retrained.")
    print()
    for opt in optimizer_names:
        print(f"- {opt}")
    print()
    
    compare_optimizers(optimizer_names, force_retrain=args.force_retrain)
    
    print("\nTo view detailed TensorBoard logs, run:")
    print("  tensorboard --logdir=runs")
    print("\nThen open http://localhost:6006 in your browser")


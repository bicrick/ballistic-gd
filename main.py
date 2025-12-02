import argparse
import torch
import torch.optim as optim
from src.data import get_dataloaders, get_full_train_data, get_collision_subset
from src.model import SimpleMLP
from src.train import train_experiment
from src.optimizers import SkeletonOptimizer, BallisticOptimizer

def get_device():
    if torch.backends.mps.is_available():
        print("Using MPS (Apple Silicon) acceleration")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Using CUDA acceleration")
        return torch.device("cuda")
    else:
        print("Using CPU")
        return torch.device("cpu")

def run_experiment(experiment_name, device, collision_pct=5.0):
    # Configuration Defaults
    EPOCHS_MAX = 50  # Maximum epochs, will early stop at 99.95% train acc
    LR = 0.01
    BATCH_SIZE = 64
    
    if experiment_name == "SGD_Minibatch":
        print("\n--- Experiment: SGD (Mini-batch) ---")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = optim.SGD(model.parameters(), lr=LR)
        hparams = {
            'optimizer': 'SGD',
            'learning_rate': LR,
            'batch_size': BATCH_SIZE,
            'max_epochs': EPOCHS_MAX
        }
        train_experiment("SGD_Minibatch", model, optimizer, train_loader, test_loader, 
                        epochs=EPOCHS_MAX, device=device, hparams=hparams)

    elif experiment_name == "SGD_Momentum":
        print("\n--- Experiment: SGD with Momentum ---")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)
        hparams = {
            'optimizer': 'SGD_Momentum',
            'learning_rate': LR,
            'momentum': 0.9,
            'batch_size': BATCH_SIZE,
            'max_epochs': EPOCHS_MAX
        }
        train_experiment("SGD_Momentum", model, optimizer, train_loader, test_loader, 
                        epochs=EPOCHS_MAX, device=device, hparams=hparams)

    elif experiment_name == "Adam":
        print("\n--- Experiment: Adam ---")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = optim.Adam(model.parameters(), lr=1e-3) 
        hparams = {
            'optimizer': 'Adam',
            'learning_rate': 1e-3,
            'batch_size': BATCH_SIZE,
            'max_epochs': EPOCHS_MAX
        }
        train_experiment("Adam", model, optimizer, train_loader, test_loader, 
                        epochs=EPOCHS_MAX, device=device, hparams=hparams)

    elif experiment_name == "Custom_Skeleton":
        print("\n--- Experiment: Custom Skeleton Optimizer ---")
        print("(Template for implementing physics-based optimizers - currently equivalent to SGD)")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = SkeletonOptimizer(model.parameters(), lr=LR)
        hparams = {
            'optimizer': 'Custom_Skeleton',
            'learning_rate': LR,
            'batch_size': BATCH_SIZE,
            'max_epochs': EPOCHS_MAX
        }
        train_experiment("Custom_Skeleton", model, optimizer, train_loader, test_loader, 
                        epochs=EPOCHS_MAX, device=device, hparams=hparams)
    
    elif experiment_name == "Adam_Extended":
        print("\n--- Experiment: Adam (Extended) ---")
        print("Same batch size and max epochs as Ballistic for fair comparison")
        train_loader, test_loader = get_dataloaders(batch_size=128)
        model = SimpleMLP()
        optimizer = optim.Adam(model.parameters(), lr=1e-3) 
        hparams = {
            'optimizer': 'Adam',
            'learning_rate': 1e-3,
            'batch_size': 128,
            'max_epochs': EPOCHS_MAX
        }
        train_experiment("Adam_Extended", model, optimizer, train_loader, test_loader, 
                        epochs=EPOCHS_MAX, device=device, hparams=hparams)
    
    elif experiment_name == "Ballistic":
        print("\n--- Experiment: Ballistic Gradient Descent (Two-Tier) ---")
        print("Simulating physical ball drop on loss landscape...")
        print("Using mini-batch for ground updates, subset for collision detection")
        print("Note: Using same LR and batch size as Adam for fair comparison")
        
        # Match Adam's settings for fair comparison
        adam_lr = 1e-3
        adam_batch_size = 64
        
        # Mini-batch for efficient ground updates
        train_loader, test_loader = get_dataloaders(batch_size=adam_batch_size)
        
        # Load collision detection subset
        print(f"Loading {collision_pct}% of training data for collision detection...")
        collision_data = get_collision_subset(subset_pct=collision_pct)
        print(f"Collision data loaded: {collision_data[0].shape}")
        
        model = SimpleMLP()
        # Physics Parameters (matching Adam exactly)
        lr = adam_lr
        betas = (0.9, 0.999)  # Adam's beta1 and beta2
        eps = 1e-8  # Adam's epsilon
        momentum = 0.9  # Not used anymore, keeping for backward compatibility
        gravity = 0.001
        dt = 1.0
        max_air_steps = 20  # Reduced from 100 to limit collision checks
        max_bisection_iters = 10
        collision_tol = 1e-3
        
        optimizer = BallisticOptimizer(model.parameters(), 
                                     lr=lr,
                                     betas=betas,
                                     eps=eps,
                                     momentum=momentum,
                                     gravity=gravity,
                                     dt=dt,
                                     max_air_steps=max_air_steps,
                                     max_bisection_iters=max_bisection_iters,
                                     collision_tol=collision_tol,
                                     collision_subset_pct=collision_pct,
                                     debug=True)  # Debug enabled
        
        hparams = {
            'optimizer': 'Ballistic_Adam',
            'learning_rate': lr,
            'beta1': betas[0],
            'beta2': betas[1],
            'eps': eps,
            'gravity': gravity,
            'dt': dt,
            'batch_size': adam_batch_size,
            'collision_pct': collision_pct,
            'collision_samples': collision_data[0].shape[0],
            'max_air_steps': max_air_steps,
            'max_bisection_iters': max_bisection_iters,
            'collision_tol': collision_tol,
            'max_epochs': EPOCHS_MAX
        }
        
        train_experiment("Ballistic", model, optimizer, train_loader, test_loader, 
                        epochs=EPOCHS_MAX, device=device, collision_data=collision_data, hparams=hparams)

    else:
        print(f"Unknown experiment: {experiment_name}")

def main():
    parser = argparse.ArgumentParser(description="Gradient Descent Playground Experiment Runner")
    parser.add_argument('--run', type=str, nargs='+', 
                        help='List of experiments to run. Options: SGD_Minibatch, SGD_Momentum, Adam, Custom_Skeleton, Ballistic')
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    parser.add_argument('--collision-pct', type=float, default=5.0,
                        help='Percentage of training data to use for collision detection (default: 5.0)')
    
    args = parser.parse_args()
    device = get_device()
    
    experiments = []
    
    # Define all available experiments
    all_experiments = ["SGD_Minibatch", "SGD_Momentum", "Adam", "Adam_Extended", "Custom_Skeleton", "Ballistic"]
    
    if args.all:
        experiments = all_experiments
    elif args.run:
        experiments = args.run
    else:
        # Default behavior if no args provided (mostly for backward compatibility or easy run)
        print("No arguments provided. Running all experiments by default...")
        experiments = all_experiments

    print(f"Running experiments: {experiments}")
    
    for exp in experiments:
        if exp in all_experiments:
            run_experiment(exp, device, collision_pct=args.collision_pct)
        else:
            print(f"Skipping unknown experiment: {exp}")

    print("\nSelected experiments completed.")
    print("Run 'python src/export_logs.py' to update dashboard data.")

if __name__ == "__main__":
    main()

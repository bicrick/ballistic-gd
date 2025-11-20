import argparse
import torch
import torch.optim as optim
from src.data import get_dataloaders, get_full_train_data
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

def run_experiment(experiment_name, device):
    # Configuration Defaults
    EPOCHS_DEFAULT = 5
    LR = 0.01
    BATCH_SIZE = 64
    
    if experiment_name == "SGD_Minibatch":
        print("\n--- Experiment: SGD (Mini-batch) ---")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = optim.SGD(model.parameters(), lr=LR)
        train_experiment("SGD_Minibatch", model, optimizer, train_loader, test_loader, epochs=EPOCHS_DEFAULT, device=device)

    elif experiment_name == "SGD_Momentum":
        print("\n--- Experiment: SGD with Momentum ---")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)
        train_experiment("SGD_Momentum", model, optimizer, train_loader, test_loader, epochs=EPOCHS_DEFAULT, device=device)

    elif experiment_name == "Adam":
        print("\n--- Experiment: Adam ---")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = optim.Adam(model.parameters(), lr=1e-3) 
        train_experiment("Adam", model, optimizer, train_loader, test_loader, epochs=EPOCHS_DEFAULT, device=device)

    elif experiment_name == "Custom_Skeleton":
        print("\n--- Experiment: Custom Skeleton Optimizer ---")
        print("(Template for implementing physics-based optimizers - currently equivalent to SGD)")
        train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
        model = SimpleMLP()
        optimizer = SkeletonOptimizer(model.parameters(), lr=LR)
        train_experiment("Custom_Skeleton", model, optimizer, train_loader, test_loader, epochs=EPOCHS_DEFAULT, device=device)
    
    elif experiment_name == "Adam_Extended":
        print("\n--- Experiment: Adam (Extended - 50 epochs for comparison) ---")
        print("Same batch size and epochs as Ballistic for fair comparison")
        train_loader, test_loader = get_dataloaders(batch_size=128)
        model = SimpleMLP()
        optimizer = optim.Adam(model.parameters(), lr=1e-3) 
        train_experiment("Adam_Extended", model, optimizer, train_loader, test_loader, epochs=50, device=device)
    
    elif experiment_name == "Ballistic":
        print("\n--- Experiment: Ballistic Gradient Descent (Two-Tier) ---")
        print("Simulating physical ball drop on loss landscape...")
        print("Using mini-batch for ground updates, full-batch for collision detection")
        
        # Mini-batch for efficient ground updates
        train_loader, test_loader = get_dataloaders(batch_size=128)
        
        # Load full training data for accurate collision detection
        print("Loading full training dataset for collision detection...")
        full_train_data = get_full_train_data()
        print(f"Full training data loaded: {full_train_data[0].shape}")
        
        model = SimpleMLP()
        # Physics Parameters
        optimizer = BallisticOptimizer(model.parameters(), 
                                     lr=0.01,
                                     momentum=0.9,
                                     gravity=0.001,
                                     dt=1.0,
                                     max_air_steps=100,
                                     max_bisection_iters=10,
                                     collision_tol=1e-3,
                                     debug=False)  # Turn off debug for cleaner comparison
        train_experiment("Ballistic", model, optimizer, train_loader, test_loader, 
                        epochs=50, device=device, full_train_data=full_train_data)

    else:
        print(f"Unknown experiment: {experiment_name}")

def main():
    parser = argparse.ArgumentParser(description="Gradient Descent Playground Experiment Runner")
    parser.add_argument('--run', type=str, nargs='+', 
                        help='List of experiments to run. Options: SGD_Minibatch, SGD_Momentum, Adam, Custom_Skeleton, Ballistic')
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    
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
            run_experiment(exp, device)
        else:
            print(f"Skipping unknown experiment: {exp}")

    print("\nSelected experiments completed.")
    print("Run 'python src/export_logs.py' to update dashboard data.")

if __name__ == "__main__":
    main()

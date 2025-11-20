import argparse
import torch
import torch.optim as optim
from src.data import get_dataloaders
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
    
    elif experiment_name == "Ballistic":
        print("\n--- Experiment: Ballistic Gradient Descent (Full Batch) ---")
        print("Simulating physical ball drop on loss landscape...")
        # Full Batch for consistent landscape
        train_loader, test_loader = get_dataloaders(batch_size=60000)
        model = SimpleMLP()
        # Physics Parameters
        # drop_height: Start reasonably above 2.3 (approx initial loss for random weights)
        optimizer = BallisticOptimizer(model.parameters(), 
                                     drop_height=2.5, 
                                     gravity=5.0,     # Lower gravity for more 'float' time
                                     elasticity=0.6,  # Lose energy on bounce
                                     dt=0.05,         # Simulation step size
                                     debug=True)
        train_experiment("Ballistic", model, optimizer, train_loader, test_loader, epochs=10, device=device)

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
    all_experiments = ["SGD_Minibatch", "SGD_Momentum", "Adam", "Custom_Skeleton", "Ballistic"]
    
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

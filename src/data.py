import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Dataset configurations
DATASET_CONFIGS = {
    'mnist': {
        'mean': (0.1307,),
        'std': (0.3081,),
        'input_size': 784,  # 28 * 28 * 1
        'num_classes': 10,
        'channels': 1,
    },
    'cifar10': {
        'mean': (0.4914, 0.4822, 0.4465),
        'std': (0.2470, 0.2435, 0.2616),
        'input_size': 3072,  # 32 * 32 * 3
        'num_classes': 10,
        'channels': 3,
    },
}

def get_dataset_config(dataset='mnist'):
    """Get configuration for a dataset."""
    if dataset not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {dataset}. Available: {list(DATASET_CONFIGS.keys())}")
    return DATASET_CONFIGS[dataset]


def get_dataloaders(batch_size, data_dir='./data', dataset='mnist'):
    """
    Downloads dataset and returns training and test DataLoaders.
    
    Args:
        batch_size (int): The batch size for training and testing.
        data_dir (str): Directory to store the dataset.
        dataset (str): Dataset to use ('mnist' or 'cifar10').
        
    Returns:
        tuple: (train_loader, test_loader)
    """
    config = get_dataset_config(dataset)
    
    # Define transforms: Convert to tensor and normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(config['mean'], config['std'])
    ])

    # Select dataset class
    if dataset == 'mnist':
        dataset_class = datasets.MNIST
    elif dataset == 'cifar10':
        dataset_class = datasets.CIFAR10
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Download and load training data
    train_dataset = dataset_class(
        root=data_dir, 
        train=True, 
        download=True, 
        transform=transform
    )

    # Download and load test data
    test_dataset = dataset_class(
        root=data_dir, 
        train=False, 
        download=True, 
        transform=transform
    )

    # Create DataLoaders
    # Optimization for MPS (Apple Silicon)
    kwargs = {'num_workers': 1, 'pin_memory': True} if torch.backends.mps.is_available() else {}
    
    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        **kwargs
    )
    
    test_loader = DataLoader(
        dataset=test_dataset, 
        batch_size=1000,  # Larger batch size for testing is fine
        shuffle=False,
        **kwargs
    )

    return train_loader, test_loader

def get_full_train_data(data_dir='./data', dataset='mnist'):
    """
    Returns the entire training dataset as a single batch for accurate loss computation.
    Used by ballistic optimizer for collision detection.
    
    Args:
        data_dir (str): Directory to store the dataset.
        dataset (str): Dataset to use ('mnist' or 'cifar10').
    
    Returns:
        tuple: (full_data_tensor, full_labels_tensor)
    """
    config = get_dataset_config(dataset)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(config['mean'], config['std'])
    ])
    
    # Select dataset class
    if dataset == 'mnist':
        dataset_class = datasets.MNIST
    elif dataset == 'cifar10':
        dataset_class = datasets.CIFAR10
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    train_dataset = dataset_class(
        root=data_dir, 
        train=True, 
        download=True, 
        transform=transform
    )
    
    # Load entire dataset into memory
    full_loader = DataLoader(
        dataset=train_dataset,
        batch_size=len(train_dataset),
        shuffle=False
    )
    
    # Get the full batch
    full_data, full_labels = next(iter(full_loader))
    
    return full_data, full_labels

def get_collision_subset(subset_pct=100.0, data_dir='./data', seed=42, dataset='mnist'):
    """
    Returns a subset of the training dataset for collision detection.
    
    Args:
        subset_pct (float): Percentage of training data to use (0-100)
        data_dir (str): Directory to store the dataset
        seed (int): Random seed for reproducibility
        dataset (str): Dataset to use ('mnist' or 'cifar10')
        
    Returns:
        tuple: (subset_data_tensor, subset_labels_tensor)
    """
    if subset_pct >= 100.0:
        return get_full_train_data(data_dir, dataset=dataset)
    
    config = get_dataset_config(dataset)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(config['mean'], config['std'])
    ])
    
    # Select dataset class
    if dataset == 'mnist':
        dataset_class = datasets.MNIST
    elif dataset == 'cifar10':
        dataset_class = datasets.CIFAR10
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    train_dataset = dataset_class(
        root=data_dir, 
        train=True, 
        download=True, 
        transform=transform
    )
    
    # Calculate subset size
    total_size = len(train_dataset)
    subset_size = int(total_size * subset_pct / 100.0)
    
    # Create random subset using torch.utils.data.Subset
    torch.manual_seed(seed)
    indices = torch.randperm(total_size)[:subset_size].tolist()
    subset_dataset = torch.utils.data.Subset(train_dataset, indices)
    
    # Load subset into memory
    subset_loader = DataLoader(
        dataset=subset_dataset,
        batch_size=len(subset_dataset),
        shuffle=False
    )
    
    # Get the subset batch
    subset_data, subset_labels = next(iter(subset_loader))
    
    print(f"Collision detection subset: {subset_size}/{total_size} samples ({subset_pct:.1f}%)")
    
    return subset_data, subset_labels

if __name__ == "__main__":
    # Test the data loading
    print("Testing data loader...")
    
    # Check for MPS availability
    if torch.backends.mps.is_available():
        print("MPS (Apple Silicon) acceleration is available.")
    else:
        print("MPS (Apple Silicon) acceleration is NOT available. Using CPU.")

    # Test MNIST
    print("\n--- Testing MNIST ---")
    train_loader, test_loader = get_dataloaders(batch_size=64, dataset='mnist')
    data_iter = iter(train_loader)
    images, labels = next(data_iter)
    print(f"MNIST Batch shape: {images.shape}")
    print(f"MNIST Labels shape: {labels.shape}")
    
    # Test CIFAR-10
    print("\n--- Testing CIFAR-10 ---")
    train_loader, test_loader = get_dataloaders(batch_size=64, dataset='cifar10')
    data_iter = iter(train_loader)
    images, labels = next(data_iter)
    print(f"CIFAR-10 Batch shape: {images.shape}")
    print(f"CIFAR-10 Labels shape: {labels.shape}")
    
    print("\nData loading successful!")

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(batch_size, data_dir='./data'):
    """
    Downloads MNIST data and returns training and test DataLoaders.
    
    Args:
        batch_size (int): The batch size for training and testing.
        data_dir (str): Directory to store the dataset.
        
    Returns:
        tuple: (train_loader, test_loader)
    """
    # Define transforms: Convert to tensor and normalize
    # MNIST mean=0.1307, std=0.3081
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download and load training data
    train_dataset = datasets.MNIST(
        root=data_dir, 
        train=True, 
        download=True, 
        transform=transform
    )

    # Download and load test data
    test_dataset = datasets.MNIST(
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

if __name__ == "__main__":
    # Test the data loading
    print("Testing data loader...")
    
    # Check for MPS availability
    if torch.backends.mps.is_available():
        print("MPS (Apple Silicon) acceleration is available.")
    else:
        print("MPS (Apple Silicon) acceleration is NOT available. Using CPU.")

    train_loader, test_loader = get_dataloaders(batch_size=64)
    
    data_iter = iter(train_loader)
    images, labels = next(data_iter)
    
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print("Data loading successful!")


import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleMLP(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[128, 64], output_size=10):
        super(SimpleMLP, self).__init__()
        
        layers = []
        # Flatten input is handled in forward, but we assume input_size matches flattened image
        
        # Create hidden layers
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
            
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        # Flatten the input: [batch_size, channels, height, width] -> [batch_size, input_size]
        x = x.view(x.size(0), -1)
        return self.network(x)

if __name__ == "__main__":
    # Test the model
    model = SimpleMLP()
    print(model)
    
    # Dummy input
    dummy_input = torch.randn(1, 1, 28, 28)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")


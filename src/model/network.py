import torch.nn as nn

class GalaxyDisturbedMassNet(nn.Module):
    """
    A simple MLP network for predicting the disturbed mass of galaxies.
    
    This model uses a 4-layer fully connected architecture with batch normalization,
    ReLU activation, and dropout for regularization, optimized for galaxy mass regression tasks.
    
    Args:
        input_dim (int): Dimension of input features. Default: 12
        output_dim (int): Dimension of output prediction. Default: 1
    """
    def __init__(self, input_dim=12, output_dim=1):
        super().__init__()
        self.model = nn.Sequential(
            # First hidden layer
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Second hidden layer
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Third hidden layer
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            # Output layer
            nn.Linear(16, output_dim)
        )

    def forward(self, x):
        """Forward pass of the network."""
        return self.model(x)


class GalaxyViolencedMassNet(nn.Module):
    """
    A MLP network for predicting the violence-induced mass of galaxies.
    
    Features a deeper 4-layer structure with consistent hidden dimensions (64)
    and mild dropout regularization, tailored for higher-dimensional input features.
    
    Args:
        input_dim (int): Dimension of input features. Default: 13
        output_dim (int): Dimension of output prediction. Default: 1
    """
    def __init__(self, input_dim=13, output_dim=1):
        super().__init__()
        self.model = nn.Sequential(
            # First hidden layer
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.05),
            
            # Second hidden layer
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.05),
            
            # Third hidden layer
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.05),
            
            # Output layer
            nn.Linear(32, output_dim)
        )

    def forward(self, x):
        """Forward pass of the network."""
        return self.model(x)
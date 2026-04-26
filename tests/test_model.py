import torch
import sys
import os

# Ensure the root directory is in the path so we can import your code
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.models.cnn_model import SimpleCNN

def test_simple_cnn_initialization():
    """Test if the model initializes without errors."""
    model = SimpleCNN()
    assert model is not None

def test_simple_cnn_forward_pass():
    """Test if the model accepts the correct input shape and outputs the correct tensor."""
    model = SimpleCNN()
    
    # Create a dummy batch of 1 image: (Batch Size, Channels, Height, Width)
    # Your model expects 3 channels (RGB) and 224x224 dimensions
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # Perform a forward pass
    output = model(dummy_input)
    
    # The output should be a tensor of shape (1, 2) since there are 2 classes (OK / Defective)
    assert output.shape == (1, 2), f"Expected output shape (1, 2), but got {output.shape}"
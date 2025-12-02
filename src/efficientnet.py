from torchvision import models
import torch.nn as nn

def make_cnn(num_classes):
    """
    Returns an EfficientNetB0 model with the specified number of
    input channels (assumed 3) and feature dimension.
    """
    
    # Load EfficientNet B0 with default (ImageNet) weights
    model = models.efficientnet_b0(weights='DEFAULT')

    # The classifier in EfficientNet is a Sequential block:
    # (classifier): Sequential(
    #   (0): Dropout(p=0.2, inplace=True)
    #   (1): Linear(in_features=1280, out_features=1000, bias=True)
    # )
    
    # Get the input features of the final linear layer
    in_features = model.classifier[1].in_features
    
    # Replace the final linear layer
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model

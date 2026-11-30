import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, TensorDataset

tensor = torch.tensor([[1,2],[3,4],[5,6]])
tensor1 = torch.tensor([[3,4],[5,6],[11,15]])
print(f"Torch: {tensor1.dtype}")
print(f"Torch: {tensor1.device}")
print(" ")
print(f"Torch: {tensor.shape}")
print(f"Torch: {tensor1.shape}")
print(" ")
print(f"Torch: {tensor.H}")

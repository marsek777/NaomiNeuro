import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision
from torchvision import datasets, models, transforms

tensor = torch.rand(3,4)
 
print(f"Form tensor: {tensor.shape}")
 
print(f"date type tensor: {tensor.dtype}")
 
print(f"Safe device tensors: {tensor.device}")
print(" ")

tensor1 = torch.tensor([[1,2],[3,4]])

print(f"First string: {tensor[0]}")
print(f"Two String: {tensor[0][1]}")

tensor1[0][1] = 4
tensor1[1] = torch.tensor([11,12])

print(tensor1)
print(" ")
print(" ")

tensor_data = torch.rand(5,6)
tensor_data1 = torch.tensor([[1,4],[6,3],[7.6,8.9]])

print(f"Form tensor: {tensor_data.shape}")
print(f"Form tensor: {tensor_data1.shape}")
print(" ")
print(f"data type tensor: {tensor_data.dtype}")
print(f"Data type tensor: {tensor_data1.dtype}")
print(" ")
print(f"Safe device tensor: {tensor_data.device}")
print(f"Safe device tensor: {tensor_data1}")
print(" ")


tensor_data_type = torch.rand(7,7)
tensor_data_type2 = torch.tensor([[4,5],[8,2],[7,8]])
print(f" Device Tensor Safe: {tensor_data_type.device}")
print(f"Device tensor Safe: {tensor_data_type2.device}")
print(torch.cuda.is_available())
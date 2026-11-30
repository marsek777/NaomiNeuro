import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

shape = (2,3,)
zeros_tensor = torch.zeros(shape)
print(f"zeros_tensor: \n {zeros_tensor} \n")

ones_tensor = torch.ones(shape)
print(f"ones_tensor: \n {ones_tensor} \n")
rand_tensor = torch.rand(shape)
print(f"rand_tensor: \n {rand_tensor} \n")
randint_tensor = torch.randint(5, 9, shape)    # тензор, заполненный случайными числами от 5 до 9
print(f"randint_tensor: \n {randint_tensor} \n")
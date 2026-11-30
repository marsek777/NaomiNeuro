import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

#Create Tenzor
x = torch.tensor([[1,2], [3,4]], dtype=torch.float32)
y = torch.tensor([[5,6], [7,8]], dtype=torch.float32)


#operation is tensor
z = x + y
print(z)

#remove tensor from GPU
if torch.cuda.is_available():
    x = x.cuda()
    y = y.cude()
    z = x+y
    print(z)

class SimpleNN(nn.Module):
    def __init__(self, input_size, output_size):
        super(SimpleNN, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self,x):
        return self.linear(x)

model = SimpleNN(input_size=2, output_size=1)
print(model)

#data
inputs = torch.tensor([[1,2], [2,3], [3,4]], dtype=torch.float32)
targets = torch.tensor([[2], [3], [4]], dtype=torch.float32)

dataset = TensorDataset(inputs, targets)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

#model
model = SimpleNN(input_size=2, output_size=1)

#function loss and optimization
criterion=nn.MSELoss()
optimizer=optim.SGD(model.parameters(), lr=0.01)

#parsing model
num_epochs = 100
for epoch in range(num_epochs):
    for x_batch, y_batch in dataloader:
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

    if(epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

x = torch.tensor([[1,2],[3,4],[5,6],[7,8]], dtype=torch.float32)
y = torch.tensor([[9,10],[11,12],[13,14],[15,16]], dtype=torch.float32)
z=x+y
print(z)
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

R_s = 1.0 #радиус Шваршильда
D = 5.0 #Расстояние до черной дыры
N = 580 #Размер изоб.

x = np.linspace(-2,2,N)
y = np.linspace(-2,2,N)
X, Y = np.meshgrid(x,y)

def bend_light(X,Y,R_s,D):
    R = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y,X)
    r = R / D
    alpha = R_s / (D* (1 - R_s/(4 * D)) * (1 + np.sqrt(1 - R_s/(D * r))))
    X_bend = R * np.cos(theta) - alpha * np.sin(theta)
    Y_bend = R * np.sin(theta) + alpha * np.cos(theta)
    return X_bend, Y_bend

X_bend, Y_bend = bend_light(X, Y, R_s, D)

plt.figure(figsize=(8,8))
plt.imshow(np.log(1 + X_bend**2 + Y_bend**2), cmap='viridis',extent=[-2,2,-2,2])
plt.title("Gravitation licension black hole(2D projection)")    
plt.colorbar(label='Intension')
plt.xlabel('X')
plt.ylabel('Y')
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

R_s = 10.0
D = 7.0
N = 800

x = np.linspace(-4,4,N)
y = np.linspace(-4,4,N)
X,Y = np.meshgrid(x,y)
R = np.sqrt (X**2 + Y**2)

def bend_light(X,Y,R_s,D):
    R = np.sqrt (X**2 + Y**2)
    theta = np.arctan2(Y,x)
    r = R / D
    alpha = R_s / (D * (1 - R_s) * (4 * D) + np.cos(theta))
    X_bend = R * np.cos(theta - alpha)
    Y_bend = R * np.sin(theta + alpha)
    return X_bend, Y_bend

X_bend, Y_bend = bend_light(X, Y, R_s, D)
plt.figure(figsize=(10,10))
plt.imshow(R,cmap='hot',extent=[-2,2,-2,2])
plt.colorbar(label='Radius')
plt.title("Hui")
plt.xlabel('X')
plt.ylabel('Y')
plt.show()
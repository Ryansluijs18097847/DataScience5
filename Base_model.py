import ssl

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

import torch
import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torchvision.datasets import ImageFolder

from pipetorch.train import *

class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(
            #C1
            torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            #C2
            torch.nn.Conv2d(32, 32, kernel_size=3, padding=0),
            torch.nn.ReLU(),
            #P1
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Dropout(0.25),
            #C3
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=0),
            torch.nn.ReLU(),
            #C4
            torch.nn.Conv2d(64, 64, kernel_size=3, padding=0),
            torch.nn.ReLU(),
            #P2
            torch.nn.MaxPool2d(kernel_size=2, padding=1),
            torch.nn.Dropout(0.25),
            #C5
            torch.nn.Conv2d(64, 128, kernel_size=3, padding=0),
            torch.nn.ReLU(),
            #C6
            torch.nn.Conv2d(128, 128, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            #P3
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Dropout(0.25),

            #Lineaire lagen
            torch.nn.Flatten(),
            torch.nn.Linear(128*2*2, 1024),   
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 10))
        
    def forward(self, x):
        return self.model(x)
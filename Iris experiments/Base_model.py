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

class NN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Linear(4, 50),   
            torch.nn.ReLU(),
            torch.nn.Linear(50, 20),
            torch.nn.Sigmoid(),
            torch.nn.Linear(20, 3))
        
    def forward(self, x):
        return self.model(x)








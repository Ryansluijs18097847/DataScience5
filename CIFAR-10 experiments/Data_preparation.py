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



class FixedValidTestSplit:
    def __init__(self, valid_test_set):
        self.valid_test_set = valid_test_set
        self.dataset_length = len(self.valid_test_set)
        self.inds = list(range(self.dataset_length))
        self.X = list(map(lambda x: np.copy(self.valid_test_set[x][0]), self.inds))
        self.y = list(map(lambda x: np.copy(self.valid_test_set[x][1]), self.inds))
    


class Bagging:
    def __init__(self, training_dataset):
        self.training_dataset = training_dataset
        self.dataset_length = len(self.training_dataset)
        self.inds = list(range(self.dataset_length))
        self.X = list(map(lambda x: np.copy(self.training_dataset[x][0]), self.inds))
        self.y = list(map(lambda x: np.copy(self.training_dataset[x][1]), self.inds))
        self._n_splits = None
        self._bagging_X = None
        self._bagging_y = None

    @property
    def n_splits(self):
        return self._n_splits

    @n_splits.setter
    def n_splits(self, n_splits):
        self._n_splits = n_splits

    def split_indices(self):
        return np.random.choice(range(0, self.dataset_length), 
                                size=int(self.dataset_length/self._n_splits), 
                                replace=False)

    def construct_bagging_dataset(self):
        indices = self.split_indices()
        self._bagging_X = np.array(self.X)[indices]
        self._bagging_y = np.array(self.y)[indices]
        
    def __len__(self):
        """
        Returns the lenght of a single split.
        """
        return len(self._bagging_X)
    
    def __getitem__(self, i):
        X, y = self._bagging_X[i], self._bagging_y[i]
        return torch.tensor(X), torch.tensor(y)






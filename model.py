# ChessNet model definition
# Defines the neural network architecture that evaluates board positions
# and outputs policy (move probabilities) and value (position evaluation)

import torch
import torch.nn as nn


class ChessNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(775, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 512)
        self.fc4 = nn.Linear(512, 256)

        self.policy = nn.Linear(256, 4672)

        self.value1 = nn.Linear(256, 64)
        self.value2 = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))

        policy = self.policy(x)

        value = torch.relu(self.value1(x))
        value = torch.tanh(self.value2(value))

        return policy, value

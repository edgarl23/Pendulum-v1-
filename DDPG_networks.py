
import torch
import torch.nn as nn
import torch.nn.functional as F

class CriticNetwork(nn.Module):
    def __init__(self, state_size,hidden_size_critic,action_size=1):
        super().__init__()

        self.fc1 = nn.Linear(state_size, hidden_size_critic)
        self.fc2 = nn.Linear(hidden_size_critic+action_size, hidden_size_critic)
        self.fc3 = nn.Linear(hidden_size_critic, 1)

    def forward(self, x,action):

        x = F.relu(self.fc1(x))
        x=torch.cat([x,action],dim=1)
        x=F.relu(self.fc2(x))
        return self.fc3(x)
    
    
class ActorNetwork(nn.Module):
    def __init__(self, state_size,hidden_size_actor):
        super().__init__()

        self.fc1 = nn.Linear(state_size, hidden_size_actor)
        self.fc2 = nn.Linear(hidden_size_actor, hidden_size_actor)
        self.fc3 = nn.Linear(hidden_size_actor, 1)
    

    def forward(self, x):

        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
    

        return torch.tanh(self.fc3(h))
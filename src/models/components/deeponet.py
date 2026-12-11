import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self,in_features : int,out_features: int,hidden_features: int,num_hidden_layers: int) -> None:
        super().__init__()

        self.linear_in = nn.Linear(in_features,hidden_features)
        self.linear_out = nn.Linear(hidden_features,out_features)
        
        self.activation = torch.tanh
        self.layers = nn.ModuleList([self.linear_in] + [nn.Linear(hidden_features, hidden_features) for _ in range(num_hidden_layers)  ])
        
    def forward(self,x):
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.linear_out(x)

# class DeepONet(nn.Module):
#     def __init__(self,latent_features,out_features,branch,trunk) -> None:
#         super().__init__()
#         self.branch = branch
#         self.trunk = trunk
#         self.fc = nn.Linear(latent_features,out_features,bias = False)

class DeepONet(nn.Module):
    def __init__(self, 
            branch_in,
            trunk_in,
            branch_hidden=128,
            trunk_hidden=128,
            branch_layers=4,
            trunk_layers=2,
            latent_features=128,
            out_features=3) -> None:
        super().__init__()
        self.branch = MLP(branch_in, latent_features,branch_hidden, num_hidden_layers=branch_layers)
        self.trunk = MLP(trunk_in, latent_features, trunk_hidden, trunk_layers)
        self.fc = nn.Linear(latent_features,out_features,bias = False)

    def forward(self,y,u):
        return self.fc(self.trunk(y)*self.branch(u))

import torch
from .base_model import BasePDEModel
from. components.deeponet import MLP, DeepONet

class DeepONet1DWrapper(BasePDEModel):
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int,
                    resolution: int =128, 
                 branch_hidden: int = 128,
                 trunk_hidden: int = 128,
                 branch_layers: int = 4,
                 trunk_layers: int = 2,
                 latent_features: int = 128,
                 use_residual: bool = False,
                 **kwargs
                 ):
                 
        super().__init__()
        self.use_residual = bool(use_residual)
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        self.latent_features = latent_features
        self.out_features = num_variables
        self.resolution = resolution

        self.branch_input = self.resolution*self.num_variables+self.num_parameters
        
        self.deep_onet = DeepONet(
            branch_in = self.branch_input,
            trunk_in = 1,
            branch_hidden = branch_hidden,
            trunk_hidden = trunk_hidden,
            branch_layers = branch_layers,
            trunk_layers = trunk_layers,
            latent_features = latent_features,
            out_features=self.out_features
        )

    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        
        states_flat = states.reshape(states.shape[0], -1)  # [B, X*V]

        input_branch = torch.cat([states_flat, parameters], dim=1)  # [B, X*V + P]
        input_branch = input_branch.unsqueeze(1)  # [B, 1, X*V + P]

        input_trunk = x.unsqueeze(-1) #[B,X,1]

        output = self.deep_onet(input_trunk, input_branch)
        if self.use_residual:
            output = states + output

        return output
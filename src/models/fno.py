import torch
from typing import Optional
from .base_model import BasePDEModel
from .components.fno1d import FNO1d
from .components.fno2d import FNO2d

# Wrapper classes for existing models
class FNO1DWrapper(BasePDEModel):
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int, 
                 modes: int = 16, 
                 width: int = 64, 
                 periodic: bool = True, 
                 padding: Optional[int] = None,
                 history: int = 1,
                 use_residual: bool = False,
                 **kwargs):
        
        super().__init__()

        self.use_residual = bool(use_residual)
        num_channels = num_variables*history + num_parameters + 1
        self.model = FNO1d(in_channels=num_channels, 
                           out_channels=num_variables, 
                           modes=modes, 
                           width=width, 
                           periodic=periodic, 
                           padding=padding)
        self.num_variables = num_variables
        self.dim = 1
    
    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        parameters = parameters.unsqueeze(1).expand(-1, states.shape[1], -1)  # [B, X, P]
        input_tensor = torch.cat([states, parameters], dim=-1)  # [B, X, V+P]
        
        output = self.model(input_tensor, x)  # [B, X, 1, num_variables]
        output = output.squeeze(-2)  # [B, X, num_channels]
        if self.use_residual:
            output = states + output
        return output

class EarlyFusionFNO1DWrapper(BasePDEModel):
    """
    Control baseline: Early Fusion FNO where the only inputs are u and \beta * u_x
    (along with grid coordinate x). No separate parameter channel is provided.
    Derivative u_x is computed using a 2nd-order finite difference approximation.
    """
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int, 
                 modes: int = 16, 
                 width: int = 64, 
                 periodic: bool = True, 
                 padding: Optional[int] = None,
                 history: int = 1,
                 use_residual: bool = True,
                 **kwargs):
        
        super().__init__()

        self.use_residual = bool(use_residual)
        self.periodic = bool(periodic)
        # in_channels: states (num_variables*history) + beta*u_x (num_variables) + grid x (1)
        num_channels = num_variables * history + num_variables + 1
        self.model = FNO1d(in_channels=num_channels, 
                           out_channels=num_variables, 
                           modes=modes, 
                           width=width, 
                           periodic=periodic, 
                           padding=padding)
        self.num_variables = num_variables
        self.dim = 1

    def compute_derivative(self, u: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute 2nd-order central finite difference approximation of du/dx.
        Respects periodic boundary conditions if self.periodic is True.
        """
        N = u.shape[1]
        if x is not None and x.shape[-1] > 1:
            dx = (x[:, 1] - x[:, 0]).view(-1, 1, 1)
        else:
            dx = 1.0 / N

        if self.periodic:
            # 2nd-order periodic central difference
            return (torch.roll(u, shifts=-1, dims=1) - torch.roll(u, shifts=1, dims=1)) / (2.0 * dx)
        else:
            # 2nd-order central difference with 1-sided boundary differences
            return torch.gradient(u, dim=1)[0] / dx

    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # states: [B, X, V]
        # parameters: [B, P]
        current_u = states[..., -self.num_variables:]
        u_x = self.compute_derivative(current_u, x)
        
        # beta * u_x: parameters is [B, P]
        beta_expanded = parameters.unsqueeze(1).expand(-1, states.shape[1], -1)  # [B, X, P]
        beta_u_x = beta_expanded * u_x  # [B, X, V]
        
        # Concatenate strictly u and beta*u_x (grid x is added inside self.model):
        input_tensor = torch.cat([states, beta_u_x], dim=-1)  # [B, X, 2*V]
        
        output = self.model(input_tensor, x)  # [B, X, 1, num_variables]
        output = output.squeeze(-2)  # [B, X, num_variables]
        if self.use_residual:
            output = current_u + output
        return output

class FNO2DWrapper(BasePDEModel):
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int, 
                 modes: int = 12, 
                 width: int = 32, 
                 periodic: bool = True, 
                 padding: Optional[int] = None,
                 history: int = 1,
                 use_residual: bool = False,
                 **kwargs):
        
        super().__init__()

        self.use_residual = bool(use_residual)
        self.num_variables = num_variables
        self.dim = 2
        num_channels = num_variables * history + num_parameters + 2

        self.model = FNO2d(in_channels=num_channels, 
                           out_channels=num_variables, 
                           modes1=modes, 
                           modes2=modes, 
                           width=width, 
                           periodic=periodic, 
                           padding=padding)
        
    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        parameters = parameters.unsqueeze(1).unsqueeze(1).expand(-1, states.shape[1], states.shape[2], -1)  # [B, X, Y, P]
        input_tensor = torch.cat([states, parameters], dim=-1)  # [B, X, Y, V+P+1]

        output = self.model(input_tensor, x)  # [B, X, Y, num_variables]
        output = output.squeeze(-2)  # [B, X, Y, num_variables]
        if self.use_residual:
            output = states + output
        return output

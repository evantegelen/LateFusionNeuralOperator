from src.models.components.fno1d import SpectralConv1d
from src.models.components.fno2d import SpectralConv2d_fast
from .base_model import BasePDEModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import  Optional

class FNO1dHyper(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_parameters: int,
        modes: int = 16,
        width: int = 64,
        periodic: bool = True,
        padding: int | None = None,
        hyper_hidden: int = 64,
        **kwargs,
    ):
        super().__init__()

        self.modes1 = modes
        self.width = width
        self.periodic = periodic
        self.num_parameters = num_parameters

        if padding is not None:
            self.padding = padding
        else:
            self.padding = None if periodic else 2

        self.fc0 = nn.Linear(in_channels, self.width)

        self.conv0 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes1)
        self.conv3 = SpectralConv1d(self.width, self.width, self.modes1)

        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, out_channels)

        # Hypernetwork: (parameters + x) -> shift for 4 layers
        self.hyper = nn.Sequential(
            nn.Linear(num_parameters + 1, hyper_hidden),
            nn.ReLU(),
            nn.Linear(hyper_hidden, 4 * self.width),
        )

    def _make_shift(self, parameters: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        # parameters: [B, P]
        # grid: [X] or [B, X]
        if grid.ndim == 1:
            grid = grid.unsqueeze(0).expand(parameters.shape[0], -1)
        grid = grid.unsqueeze(-1)  # [B, X, 1]

        params = parameters.unsqueeze(1).expand(-1, grid.shape[1], -1)  # [B, X, P]
        hyper_in = torch.cat([params, grid], dim=-1)  # [B, X, P+1]

        shift = self.hyper(hyper_in)          # [B, X, 4*width]
        return shift.permute(0, 2, 1)         # [B, 4*width, X]

    def forward(self, x: torch.Tensor, parameters: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        # x: [B, X, V], grid: [X] or [B, X]
        if grid is None:
            raise ValueError("grid (x) is required for hyper conditioning")

        if grid.ndim == 1:
            grid_in = grid.unsqueeze(-1)      # [X, 1]
        else:
            grid_in = grid.unsqueeze(-1)      # [B, X, 1]

        x = torch.cat([x, grid_in], dim=-1)   # [B, X, V+1]
        x = self.fc0(x)                       # [B, X, width]
        x = x.permute(0, 2, 1)                # [B, width, X]

        if self.padding is not None:
            x = F.pad(x, [0, self.padding])

        shift = self._make_shift(parameters, grid)  # [B, 4*width, X]
        if self.padding is not None:
            shift = F.pad(shift, [0, self.padding])

        x = self.conv0(x) + self.w0(x) + shift[:, 0:self.width, :]
        x = F.gelu(x)

        x = self.conv1(x) + self.w1(x) + shift[:, self.width:2*self.width, :]
        x = F.gelu(x)

        x = self.conv2(x) + self.w2(x) + shift[:, 2*self.width:3*self.width, :]
        x = F.gelu(x)

        x = self.conv3(x) + self.w3(x) + shift[:, 3*self.width:4*self.width, :]

        if self.padding is not None:
            x = x[..., : -self.padding]

        x = x.permute(0, 2, 1)   # [B, X, width]
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x.unsqueeze(-2)
    
class HyperFNO1DWrapper(BasePDEModel):
    def __init__(
        self,
        num_variables: int,
        num_parameters: int,
        modes: int = 16,
        width: int = 64,
        periodic: bool = True,
        padding: Optional[int] = None,
        history: int = 1,
        hyper_hidden: int = 64,
        use_residual: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.use_residual = bool(use_residual)
        num_channels = num_variables * history + 1  # state + x
        self.model = FNO1dHyper(
            in_channels=num_channels,
            out_channels=num_variables,
            num_parameters=num_parameters,
            modes=modes,
            width=width,
            periodic=periodic,
            padding=padding,
            hyper_hidden=hyper_hidden,
        )
        self.num_variables = num_variables
        self.dim = 1

    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        output = self.model(states, parameters, x)
        out = output.squeeze(-2)
        if self.use_residual:
            out = states + out
        return out

class FNO2dHyper(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_parameters: int,
        modes1: int = 12,
        modes2: int = 12,
        width: int = 32,
        periodic: bool = True,
        padding: int | None = None,
        hyper_hidden: int = 64,
    ):
        super().__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.periodic = periodic
        self.num_parameters = num_parameters

        if padding is not None:
            self.padding = padding
        else:
            self.padding = None if periodic else 2

        self.fc0 = nn.Linear(in_channels, self.width)

        self.conv0 = SpectralConv2d_fast(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d_fast(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d_fast(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d_fast(self.width, self.width, self.modes1, self.modes2)

        self.w0 = nn.Conv2d(self.width, self.width, 1)
        self.w1 = nn.Conv2d(self.width, self.width, 1)
        self.w2 = nn.Conv2d(self.width, self.width, 1)
        self.w3 = nn.Conv2d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, out_channels)

        # Hypernetwork: (parameters + x + y) -> shift for 4 layers
        self.hyper = nn.Sequential(
            nn.Linear(num_parameters + 2, hyper_hidden),
            nn.ReLU(),
            nn.Linear(hyper_hidden, 4 * self.width),
        )

    def _make_shift(self, parameters: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        # parameters: [B, P]
        # grid: [X, Y, 2] or [B, X, Y, 2]
        if grid.ndim == 3:
            grid = grid.unsqueeze(0).expand(parameters.shape[0], -1, -1, -1)
        
        params = parameters.unsqueeze(1).unsqueeze(2).expand(-1, grid.shape[1], grid.shape[2], -1)  # [B, X, Y, P]
        hyper_in = torch.cat([params, grid], dim=-1)  # [B, X, Y, P+2]

        shift = self.hyper(hyper_in)          # [B, X, Y, 4*width]
        return shift.permute(0, 3, 1, 2)         # [B, 4*width, X, Y]

    def forward(self, x: torch.Tensor, parameters: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        # x: [B, X, Y, V], grid: [X, Y, 2] or [B, X, Y, 2]
        if grid is None:
            raise ValueError("grid (x) is required for hyper conditioning")

        if grid.ndim == 3:
            grid_in = grid.unsqueeze(0).expand(x.shape[0], -1, -1, -1)      # [B, X, Y, 2]
        else:
            grid_in = grid      # [B, X, Y, 2]

        x = torch.cat([x, grid_in], dim=-1)   # [B, X, Y, V+2]
        x = self.fc0(x)                       # [B, X, Y, width]
        x = x.permute(0, 3, 1, 2)                # [B, width, X, Y]

        if self.padding is not None:
            x = F.pad(x, [0, self.padding, 0, self.padding])

        shift = self._make_shift(parameters, grid)  # [B, 4*width, X, Y]
        if self.padding is not None:
            shift = F.pad(shift, [0, self.padding, 0, self.padding])

        x = self.conv0(x) + self.w0(x) + shift[:, 0:self.width, :, :]
        x = F.gelu(x)

        x = self.conv1(x) + self.w1(x) + shift[:, self.width:2*self.width, :, :]
        x = F.gelu(x)

        x = self.conv2(x) + self.w2(x) + shift[:, 2*self.width:3*self.width, :, :]
        x = F.gelu(x)

        x = self.conv3(x) + self.w3(x) + shift[:, 3*self.width:4*self.width, :, :]

        if self.padding is not None:
            x = x[..., : -self.padding, : -self.padding]

        x = x.permute(0, 2, 3, 1)   # [B, X, Y, width]
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x.unsqueeze(-2)

class HyperFNO2DWrapper(BasePDEModel):
    def __init__(
        self,
        num_variables: int,
        num_parameters: int,
        modes: int = 12,
        width: int = 32,
        periodic: bool = True,
        padding: Optional[int] = None,
        history: int = 1,
        hyper_hidden: int = 64,
        use_residual: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.use_residual = bool(use_residual)
        num_channels = num_variables * history + 2  # state + x + y
        self.model = FNO2dHyper(
            in_channels=num_channels,
            out_channels=num_variables,
            num_parameters=num_parameters,
            modes1=modes,
            modes2=modes,
            width=width,
            periodic=periodic,
            padding=padding,
            hyper_hidden=hyper_hidden,
        )
        self.num_variables = num_variables
        self.dim = 2

    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        output = self.model(states, parameters, x)
        out = output.squeeze(-2)
        if self.use_residual:
            out = states + out
        return out
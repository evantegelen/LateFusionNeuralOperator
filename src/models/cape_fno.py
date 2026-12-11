"""
If you also want to run CAPE-FNO benchmarks:

1. Install CAPE locally: https://github.com/nec-research/CAPE-ML4Sci
2. In CAPE `models/PrmEmb/PrmEmb.py` (or `models/PrmEmbd/PrmEmbd.py`, depending on CAPE version), edit the block around lines 338-340:
   - remove `sigmoid` and `log`
   - use `x_p` as direct input to `gelu`
   - this avoids issues with negative data values
3. Add CAPE location to your local `.env` file. And make sure it is added to the path here.

"""

import os
from dotenv import load_dotenv
load_dotenv()
import sys
sys.path.insert(0, os.getenv('CAPE_ML4SCI_PATH'))
import torch
from typing import Dict, Any, Optional
from CAPE.models.PrmEmbd.PrmEmbd import _wrap_model
from .components.fno1d import FNO1d
from .components.fno2d import FNO2d
from .base_model import BasePDEModel

# Wrapper classes for existing model
class CAPE_FNO1DWrapper(BasePDEModel):
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int, 
                 modes: int = 16, 
                 width: int = 64, 
                 periodic: bool = True, 
                 padding: Optional[int] = None, 
                 embedding_weight: float = 1e-5,
                 history: int = 1,
                 use_residual: bool = False,
                 **kwargs):
        
        super().__init__()
        
        self.use_residual = bool(use_residual)
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        self.embedding_weight = float(embedding_weight)

        num_channels = num_channels = 2*num_variables +  1

        # Create base FNO model
        self.base_fno = FNO1d(
            in_channels=num_channels, 
            out_channels=2*num_variables, 
            modes=modes, 
            width=width, 
            periodic=periodic, 
            padding=padding
        )
        # Wrap with CAPE parameter embedding
        self.cape_model = _wrap_model(
            self.base_fno, 
            widening_factor=16,
            kernel_size=5,
            num_params=num_parameters,
            num_PrmEmb_Pre=1,
            num_channels = num_variables,
            n_dim=1,
        )

    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        output = self.cape_model(states, parameters, x)
        self.last_embedding = output[1].squeeze(-2)  # Store last embedding for CAPE loss
        out = output[0].squeeze(-2)
        if self.use_residual:
            out = states + out
        return out
    
    def get_loss_components(self, pred: torch.Tensor, target: torch.Tensor, 
                           batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        loss_components = {}
        # Add CAPE loss if available
        if hasattr(self, 'last_embedding') and self.last_embedding is not None:
            embedding_loss = torch.nn.functional.mse_loss(self.last_embedding, target)
            loss_components['embedding_loss'] = self.embedding_weight * embedding_loss
        return loss_components
    
# Wrapper classes for existing models
class CAPE_FNO2DWrapper(BasePDEModel):
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int, 
                 modes: int = 12, 
                 width: int = 32, 
                 periodic: bool = True, 
                 padding: Optional[int] = None,
                 embedding_weight: float = 1e-5, 
                 history: int = 1,
                 normed_dim: list = [128, 128],
                 use_residual: bool = False,
                 **kwargs):
        
        super().__init__()

        self.use_residual = bool(use_residual)
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        num_channels = 2*num_variables  + 2
        self.embedding_weight = float(embedding_weight)

        # Create base FNO model
        self.base_fno = FNO2d(
            in_channels=num_channels, 
            out_channels=2*num_variables, 
            modes1=modes, 
            modes2=modes, 
            width=width, 
            periodic=periodic, 
            padding=padding
        )
        # Wrap with CAPE parameter embedding
        self.cape_model = _wrap_model(
            self.base_fno, 
            widening_factor=16,
            kernel_size=5,
            num_params=num_parameters,
            num_PrmEmb_Pre=1,
            n_dim=2,
            normed_dim=normed_dim,
            num_channels_PrmEmb=1,
            num_channels = num_variables
        )

    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        output = self.cape_model(states, parameters, x)
        self.last_embedding = output[1].squeeze(-2)  # Store last embedding for CAPE loss
        out = output[0].squeeze(-2)
        if self.use_residual:
            out = states + out
        return out
    
    def get_loss_components(self, pred: torch.Tensor, target: torch.Tensor, 
                           batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        loss_components = {}
        # Add CAPE loss if available
        if hasattr(self, 'last_embedding') and self.last_embedding is not None:
            embedding_loss = torch.nn.functional.mse_loss(self.last_embedding, target)
            loss_components['embedding_loss'] = self.embedding_weight * embedding_loss
        return loss_components

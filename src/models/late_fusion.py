import torch
from typing import Dict, Any, Optional
from .components.fno1d import FNO1d
from .components.fno2d import FNO2d
from .components.deeponet import DeepONet
from .components.libraries import (
    PolynomialLibrary, 
    SimpleLibrary, 
    ExtensiveLibrary, 
    AdditiveLibrary, 
    HigherOrderLibrary,
    BilinearFusion,
    MLPFusion,
    CrossAttentionFusion
)
from .components.sparse_regression import SparseRegressionLayer
from .base_model import BasePDEModel
from .components.cno1d import CNO1d

class LateFusion1DWrapper(BasePDEModel):
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int, 
                 num_hidden: int = 4, 
                 modes: int = 16, 
                 width: int = 64, 
                 periodic: bool = True, 
                 padding: Optional[int] = None,
                 library_type: str = 'polynomial', 
                 order_states: int = 2,
                 order_parameters: int = 1,
                 sparsity_weight: float = 1e-3,
                 operator: str = 'FNO',
                 history: int = 1,
                 # DeepONet-specific params (ignored for FNO/CNO)
                 resolution: int = 128,
                 branch_hidden: int = 128,
                 trunk_hidden: int = 128,
                 branch_layers: int = 4,
                 trunk_layers: int = 2,
                 latent_features: int = 128,
                 **kwargs,):
        
        super().__init__()
        self.operator_type = operator
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        self.library_type = library_type
        self.sparsity_weight = float(sparsity_weight)
        self.use_residual = bool(kwargs.get("use_residual", True))

        if operator == 'FNO':
            self.operator = FNO1d(in_channels=num_variables * history + 1, 
                                  out_channels=num_hidden, 
                                  modes=modes, width=width,
                                  periodic=periodic, padding=padding)
        elif operator == 'CNO':
            self.operator = CNO1d(in_channels=num_variables * history + 1,
                                  out_channels=num_hidden,
                                  size=128, N_layers=4, N_res=4,
                                  N_res_neck=4, channel_multiplier=16, use_bn=False)
        elif operator == 'deepOnet':
            self.operator = DeepONet(
                branch_in=resolution * num_variables,  # no params — late fusion handles them
                trunk_in=1,
                branch_hidden=branch_hidden,
                trunk_hidden=trunk_hidden,
                branch_layers=branch_layers,
                trunk_layers=trunk_layers,
                latent_features=latent_features,
                out_features=num_hidden,
            )
        else:
            raise ValueError(f"Unsupported operator: {operator!r}")

        # Group A: Explicit symbolic libraries + sparse regression
        if library_type == 'polynomial':
            self.library = PolynomialLibrary(order_states=int(order_states), 
                                             order_parameters=int(order_parameters),
                                             num_variables=num_variables, 
                                             num_parameters=num_parameters, 
                                             hidden_dim=int(num_hidden), 
                                             include_interactions=kwargs.get('include_interactions', True))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type == 'simple':
            self.library = SimpleLibrary(num_variables=num_variables, 
                                         num_parameters=num_parameters, 
                                         hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type == 'extensive':
            self.library = ExtensiveLibrary(num_variables=num_variables,
                                            num_parameters=num_parameters,
                                            hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type in ['additive', 'misspecified_additive']:
            self.library = AdditiveLibrary(order_states=int(order_states),
                                           order_parameters=int(order_parameters),
                                           num_variables=num_variables,
                                           num_parameters=num_parameters,
                                           hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type in ['higher_order', 'misspecified_higher_order', 'higher_order_dependence']:
            min_order = int(kwargs.get('min_order_parameters', 2))
            max_order = int(kwargs.get('max_order_parameters', order_parameters if int(order_parameters) >= min_order else min_order))
            self.library = HigherOrderLibrary(order_states=int(order_states),
                                              min_order_parameters=min_order,
                                              max_order_parameters=max_order,
                                              include_interactions=kwargs.get('include_interactions', True),
                                              num_variables=num_variables,
                                              num_parameters=num_parameters,
                                              hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        # Group B: Dense end-to-end fusion baselines
        elif library_type == 'bilinear':
            self.fusion_module = BilinearFusion(hidden_dim=int(num_hidden), 
                                                num_parameters=num_parameters, 
                                                output_dim=num_variables)
        elif library_type == 'mlp':
            self.fusion_module = MLPFusion(hidden_dim_H=int(num_hidden), 
                                           param_dim_P=num_parameters, 
                                           mlp_hidden_dim=kwargs.get('mlp_hidden_dim', 16), 
                                           output_dim=num_variables)
        elif library_type == 'cross_attention':
            self.fusion_module = CrossAttentionFusion(hidden_dim_H=int(num_hidden), 
                                                      param_dim_P=num_parameters, 
                                                      output_dim=num_variables,
                                                      num_heads=kwargs.get('num_heads', 1))
        else:
            raise ValueError(f"Unsupported library_type: {library_type!r}")

    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        
        # Forward through operator
        if self.operator_type == 'deepOnet':
            input_branch = states.reshape(states.shape[0], -1)  # [B, X*V]
            input_branch = input_branch.unsqueeze(1)  # [B, 1, X*V + P]
            input_trunk = x.unsqueeze(-1) #[B,X,1]
            hidden = self.operator(input_trunk, input_branch) #[B, X, num_hidden]
        elif self.operator_type == 'CNO':
            hidden = self.operator(states, x).squeeze(1)       # [B, X, num_hidden]
        else:  # FNO
            hidden = self.operator(states, x).squeeze(-2)      # [B, X, num_hidden]
        
        # Fusion stage
        if hasattr(self, 'library') and hasattr(self, 'regression'):
            library_output = self.library(hidden, parameters)      # [B, X, library_size]
            output = self.regression(library_output)               # [B, X, num_variables]
        else:
            output = self.fusion_module(hidden, parameters)        # [B, X, num_variables]

        if self.use_residual:
            last_state = states[..., -self.num_variables:]             # [B, X, num_variables]
            return last_state + output
        return output
    
    def get_loss_components(self, pred, target, batch):
        if hasattr(self, 'regression') and hasattr(self.regression, 'get_sparsity_loss'):
            return {'sparsity_loss': self.sparsity_weight * self.regression.get_sparsity_loss()}
        return {'sparsity_loss': torch.tensor(0.0, device=pred.device)}

    
class LateFusionFNO2dWrapper(BasePDEModel):
    def __init__(self, 
                 num_variables: int, 
                 num_parameters: int, 
                 num_hidden:int=4, 
                 modes: int = 12, 
                 width: int = 32, 
                 periodic: bool = True, 
                 padding: Optional[int] = None,
                 library_type: str = 'polynomial', 
                 order_states: int = 2,
                 order_parameters: int = 1,
                 sparsity_weight: float = 1e-3,
                 history: int = 1,
                 **kwargs,):
        super().__init__()

        # Use FNO2d for 2D data
        self.fno = FNO2d(in_channels=num_variables*history+2, 
                         out_channels=num_hidden, 
                         modes1=modes,
                         modes2=modes, 
                         width=width,
                         periodic=periodic, 
                         padding=padding)
        self.library_type = library_type
        self.dim = 2
        self.sparsity_weight = float(sparsity_weight)
        self.use_residual = bool(kwargs.get("use_residual", True))
        self.num_variables = num_variables

        # Group A: Explicit symbolic libraries + sparse regression
        if library_type == 'polynomial':
            self.library = PolynomialLibrary(order_states=int(order_states), 
                                             order_parameters=int(order_parameters),
                                             num_variables=num_variables, 
                                             num_parameters=num_parameters, 
                                             hidden_dim=int(num_hidden), 
                                             include_interactions=kwargs.get('include_interactions', True))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type == 'simple':
            self.library = SimpleLibrary(num_variables=num_variables, 
                                         num_parameters=num_parameters, 
                                         hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type == 'extensive':
            self.library = ExtensiveLibrary(num_variables=num_variables,
                                            num_parameters=num_parameters,
                                            hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type in ['additive', 'misspecified_additive']:
            self.library = AdditiveLibrary(order_states=int(order_states),
                                           order_parameters=int(order_parameters),
                                           num_variables=num_variables,
                                           num_parameters=num_parameters,
                                           hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        elif library_type in ['higher_order', 'misspecified_higher_order', 'higher_order_dependence']:
            min_order = int(kwargs.get('min_order_parameters', 2))
            max_order = int(kwargs.get('max_order_parameters', order_parameters if int(order_parameters) >= min_order else min_order))
            self.library = HigherOrderLibrary(order_states=int(order_states),
                                              min_order_parameters=min_order,
                                              max_order_parameters=max_order,
                                              include_interactions=kwargs.get('include_interactions', True),
                                              num_variables=num_variables,
                                              num_parameters=num_parameters,
                                              hidden_dim=int(num_hidden))
            self.regression = SparseRegressionLayer(library_size=self.library.library_size, 
                                                    output_dim=num_variables, 
                                                    l1_reg=float(sparsity_weight))
        # Group B: Dense end-to-end fusion baselines
        elif library_type == 'bilinear':
            self.fusion_module = BilinearFusion(hidden_dim=int(num_hidden), 
                                                num_parameters=num_parameters, 
                                                output_dim=num_variables)
        elif library_type == 'mlp':
            self.fusion_module = MLPFusion(hidden_dim_H=int(num_hidden), 
                                           param_dim_P=num_parameters, 
                                           mlp_hidden_dim=kwargs.get('mlp_hidden_dim', 16), 
                                           output_dim=num_variables)
        elif library_type == 'cross_attention':
            self.fusion_module = CrossAttentionFusion(hidden_dim_H=int(num_hidden), 
                                                      param_dim_P=num_parameters, 
                                                      output_dim=num_variables,
                                                      num_heads=kwargs.get('num_heads', 1))
        else:
            raise ValueError(f"Unsupported library_type: {library_type!r}")
    
    def forward(self, states: torch.Tensor, parameters: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: [B, X, Y, V] - Input states  
            parameters: [B, P] - Input parameters
            x: [B, X] - X coordinates
        """
        batch_size = states.shape[0]
        
        # Forward through FNO2D
        fno_output = self.fno(states, x)  # [B, X, Y, 1, H]
        fno_output = fno_output.squeeze(-2)  # [B, X, Y, H]
        # Reshape for library processing: [B, X*Y, H]
        batch_size, x_dim, y_dim, hidden_dim = fno_output.shape
        fno_output_flat = fno_output.view(batch_size, x_dim * y_dim, hidden_dim)

        # Fusion stage
        if hasattr(self, 'library') and hasattr(self, 'regression'):
            library_output = self.library(fno_output_flat, parameters)  # [B, X*Y, library_size]
            regression_output = self.regression(library_output)         # [B, X*Y, num_variables]
        else:
            regression_output = self.fusion_module(fno_output_flat, parameters)  # [B, X*Y, num_variables]

        # Reshape back to 2D: [B, X, Y, V]
        output = regression_output.view(batch_size, x_dim, y_dim, -1)
        
        if self.use_residual:
            last_state = states[..., -self.num_variables:]  # [B, X, Y, num_variables]
            return last_state + output
        return output
    
    def get_loss_components(self, pred: torch.Tensor, target: torch.Tensor, 
                           batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Add sparsity loss component"""
        if hasattr(self, 'regression') and hasattr(self.regression, 'get_sparsity_loss'):
            sparsity_loss = self.regression.get_sparsity_loss()
            return {
                'sparsity_loss': self.sparsity_weight * sparsity_loss
            }
        return {'sparsity_loss': torch.tensor(0.0, device=pred.device)}



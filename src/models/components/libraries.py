"""
Function libraries for sparse regression in PDE modeling.
"""
import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Dict, Any
from abc import ABC, abstractmethod
import itertools
from math import comb

class BaseLibrary(nn.Module, ABC):
    """Base class for function libraries"""
    
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        """
        Build library from hidden states and parameters
        
        Args:
            hidden_states: [B, X, H] - Hidden states from FNO
            parameters: [B, P] - Input parameters    
        Returns:
            library: [B, X, L] - Library functions where L is library size
        """
        pass
    
    @abstractmethod
    def get_library_size(self, hidden_dim: int, param_dim: int) -> int:
        """Return the size of the library given input dimensions"""
        pass
    
    @abstractmethod
    def get_feature_names(self, hidden_dim: int, param_dim: int) -> List[str]:
        """Return list of feature names for interpretation"""
        pass


class IdentityLibrary(BaseLibrary):
    """Identity library: maps all inputs to themselves"""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, X, H]
            parameters: [B, P]
        Returns:
            library: [B, X, H+P] - Concatenated hidden states and parameters
        """
        batch_size, spatial_size, hidden_dim = hidden_states.shape
        param_dim = parameters.shape[1]
        
        parameters_expanded = parameters.unsqueeze(1).expand(-1, spatial_size, -1) #[B, X, P] Expand parameters to spatial dimensions

        library = torch.cat([hidden_states, parameters_expanded], dim=-1)  # [B, X, H+P] Concatenate hidden states and parameters        
        return library
    
    def get_library_size(self, hidden_dim: int, param_dim: int) -> int:
        return hidden_dim + param_dim
    
    def get_feature_names(self, hidden_dim: int, param_dim: int) -> List[str]:
        """Return feature names for identity library"""
        feature_names = []
        
        # Hidden state names: u1, u2, u3, ...
        for i in range(hidden_dim):
            feature_names.append(f"u{i+1}")
        
        # Parameter names: p1, p2, p3, ...
        for i in range(param_dim):
            feature_names.append(f"p{i+1}")
        
        return feature_names

class PolynomialLibrary(BaseLibrary):
    """Polynomial library: creates polynomial combinations of features"""
    
    def __init__(self, order_states: int = 2, order_parameters: int = 1, include_interactions: bool = True, num_variables: int = 1, num_parameters: int = 1, hidden_dim: int = 4):
        super().__init__()
        self.order_states = order_states
        self.order_parameters = order_parameters
        self.include_interactions = include_interactions
        self.num_parameters = num_parameters
        self.num_variables = num_variables
        self.hidden_dim = hidden_dim
        self.library_size = self.get_library_size()
        
    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, X, H]
            parameters: [B, P]
        Returns:
            library: [B, X, L] - Polynomial library
        """
        batch_size, spatial_size, hidden_dim = hidden_states.shape
        parameters_expanded = parameters.unsqueeze(1).expand(-1, spatial_size, -1)  # [B, X, P]
        
        # Step 1: Create polynomial library for states (including bias)
        states_library = self._create_polynomial_terms(hidden_states, self.order_states)  # [B, X, L_states]
        # Step 2: Create polynomial library for parameters (including bias)
        params_library = self._create_polynomial_terms(parameters_expanded, self.order_parameters)  # [B, X, L_params]
        
        # Step 3: Combine libraries based on interaction setting
        if self.include_interactions:
            combined_library = self._combine_libraries(states_library, params_library)  # [B, X, L_states * L_params]
        else:
            combined_library = torch.cat([states_library, params_library], dim=-1)  # [B, X, L_states + L_params]
        
        return combined_library

    def _create_polynomial_terms(self, features: torch.Tensor, max_order: int) -> torch.Tensor:
        """
        Create all polynomial terms up to max_order for given features (always includes bias)
        
        Args:
            features: [B, X, F] - Input features
            max_order: Maximum polynomial order
            
        Returns:
            polynomial_terms: [B, X, L] - All polynomial combinations including bias
        """
        batch_size, spatial_size, n_features = features.shape
        all_terms = []
        
        # Always add bias term (degree 0)
        bias_term = torch.ones(batch_size, spatial_size, 1, device=features.device)
        all_terms.append(bias_term)
        
        # Generate polynomial terms for each degree from 1 to max_order
        for degree in range(1, max_order + 1):
            degree_terms = self._generate_degree_terms(features, degree)
            all_terms.extend(degree_terms)
        
        # Concatenate all terms
        return torch.cat(all_terms, dim=-1)  # [B, X, sum of all combinations]
    
    def _generate_degree_terms(self, features: torch.Tensor, degree: int) -> List[torch.Tensor]:
        """Generate all polynomial terms of a specific degree"""
        batch_size, spatial_size, n_features = features.shape
        terms = []
        
        # Generate all combinations with replacement for the given degree
        for combination in itertools.combinations_with_replacement(range(n_features), degree):
            term = torch.ones(batch_size, spatial_size, 1, device=features.device)
            for feature_idx in combination:
                term = term * features[:, :, feature_idx:feature_idx+1]
            terms.append(term)
        return terms
    
    def _combine_libraries(self, states_library: torch.Tensor, params_library: torch.Tensor) -> torch.Tensor:
        """
        Combine states and parameters libraries by taking all products (interactions)
        
        Args:
            states_library: [B, X, L_states]
            params_library: [B, X, L_params]
            
        Returns:
            combined: [B, X, L_states * L_params]
        """
        n_states_terms = states_library.shape[2]
        n_params_terms = params_library.shape[2]
        
        combined_terms = []
        
        # Take all combinations of state terms with parameter terms
        for i in range(n_states_terms):
            for j in range(n_params_terms):
                # Multiply state term with parameter term
                combined_term = states_library[:, :, i:i+1] * params_library[:, :, j:j+1]  # [B, X, 1]
                combined_terms.append(combined_term)
        
        return torch.cat(combined_terms, dim=-1)  # [B, X, L_states * L_params]
    
    def get_library_size(self) -> int:
        """Calculate total library size (always includes bias terms)"""
        
        # Calculate size of states polynomial library (including bias)
        states_size = 1  # bias term
        for degree in range(1, self.order_states + 1):
            states_size += comb(self.hidden_dim + degree - 1, degree)
        
        # Calculate size of parameters polynomial library (including bias)
        params_size = 1  # bias term
        for degree in range(1, self.order_parameters + 1):
            params_size += comb(self.num_parameters + degree - 1, degree)
        
        if self.include_interactions:
            # Combined size is product of both libraries (all interactions)
            combined_size = states_size * params_size
        else:
            # Combined size is sum of both libraries (no interactions)
            combined_size = states_size + params_size
            
        return combined_size
    
    def get_feature_names(self, hidden_dim: int, param_dim: int) -> List[str]:
        """Return feature names for polynomial library"""
        
        # Create state feature names: u1, u2, u3, ...
        state_names = [f"u{i+1}" for i in range(hidden_dim)]
        
        # Create parameter feature names: p1, p2, p3, ...
        param_names = [f"p{i+1}" for i in range(param_dim)]
        
        # Generate states polynomial feature names
        states_features = self._generate_polynomial_feature_names(state_names, self.order_states)
        
        # Generate parameters polynomial feature names
        params_features = self._generate_polynomial_feature_names(param_names, self.order_parameters)
        
        if self.include_interactions:
            # Create all combinations of state and parameter features
            combined_features = []
            for state_feature in states_features:
                for param_feature in params_features:
                    if state_feature == "1" and param_feature == "1":
                        combined_features.append("1")
                    elif state_feature == "1":
                        combined_features.append(param_feature)
                    elif param_feature == "1":
                        combined_features.append(state_feature)
                    else:
                        combined_features.append(f"{state_feature}*{param_feature}")
            return combined_features
        else:
            # Simply concatenate state and parameter features
            return states_features + params_features
    
    def _generate_polynomial_feature_names(self, feature_names: List[str], max_order: int) -> List[str]:
        """Generate polynomial feature names for given base features"""
        all_features = []
        
        # Always add bias term
        all_features.append("1")
        
        # Generate polynomial terms for each degree
        for degree in range(1, max_order + 1):
            degree_features = self._generate_degree_feature_names(feature_names, degree)
            all_features.extend(degree_features)
        
        return all_features
    
    def _generate_degree_feature_names(self, feature_names: List[str], degree: int) -> List[str]:
        """Generate feature names for a specific polynomial degree"""
        feature_strings = []
        n_features = len(feature_names)
        
        # Generate all combinations with replacement for the given degree
        for combination in itertools.combinations_with_replacement(range(n_features), degree):
            # Create feature name string
            if degree == 1:
                feature_strings.append(feature_names[combination[0]])
            else:
                # For higher degrees, create products like "u1*u2" or "u1^2"
                feature_counts = {}
                for idx in combination:
                    feature_counts[idx] = feature_counts.get(idx, 0) + 1
                
                feature_parts = []
                for idx, count in sorted(feature_counts.items()):
                    if count == 1:
                        feature_parts.append(feature_names[idx])
                    else:
                        feature_parts.append(f"{feature_names[idx]}^{count}")
                
                feature_strings.append("*".join(feature_parts))
        
        return feature_strings
    

class SimpleLibrary(BaseLibrary):
    """Simple library that just returns the parameter multiplied with the hidden states so:
    library = [p1*h1, p2*h2, h3, h4] if hidden_dim=4 and n_parameters = 2 where p1 is the first parameter and u1, u2, ... are the hidden states
    """
    
    def __init__(self, num_variables: int = 1, num_parameters: int = 1, hidden_dim: int = 4):
        super().__init__()
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        self.hidden_dim = hidden_dim
        self.library_size = self.get_library_size()

        if self.num_parameters> self.hidden_dim:
            raise ValueError(f"Number of parameters ({self.num_parameters}) cannot be greater than hidden dimension ({self.hidden_dim})")
                
    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        batch_size, spatial_size, hidden_dim = hidden_states.shape
        parameters_expanded = parameters.unsqueeze(1).expand(-1, spatial_size, -1)  # [B, X, P]
        
        library = self._create_library(hidden_states, parameters_expanded)
        return library
    
    def _create_library(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:

        batch_size, spatial_size, hidden_dim = hidden_states.shape
        param_dim = parameters.shape[-1]

        # Create library by multiplying each hidden state with the first parameter and concatenating the remaining hidden states
        param_multiplied = hidden_states[:, :, :param_dim] * parameters  # [B, X, P]
        remaining_hidden = hidden_states[:, :, param_dim:]  # [B, X, H-P]
                
        library = torch.cat([param_multiplied, remaining_hidden], dim=-1)  # [B, X, H]
        return library
    
    def get_library_size(self) -> int:
        return self.hidden_dim
    
    def get_feature_names(self, hidden_dim: int, param_dim: int) -> List[str]:
        feature_names = []
        # Parameter-multiplied hidden state names: p1*u1, p2*u2, ...
        for i in range(param_dim):
            feature_names.append(f"p{i+1}*u{i+1}")
        # Remaining hidden state names: u{param_dim+1}, u{param_dim+2}, ...
        for i in range(param_dim, hidden_dim):
            feature_names.append(f"u{i+1}")
        return feature_names


class ExtensiveLibrary(BaseLibrary):
    """Extensive candidate library for sparse regression.

    Terms included for hidden states (h_i) and parameters (beta_j):
    1. Base & Linear Terms: 1 (bias), h_i, beta_j
    2. High-Order Polynomials & Cross-Terms: h_i^2, beta_j^2, h_i*h_k, beta_j*h_i, beta_j*beta_k
    3. Trigonometric functions: sin(h_i), cos(h_i)
    4. Parameter-modulated non-linearities: beta_j*sin(h_i), beta_j*cos(h_i)
    """

    def __init__(
        self,
        num_variables: int = 1,
        num_parameters: int = 1,
        hidden_dim: int = 4,
    ):
        super().__init__()
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        self.hidden_dim = hidden_dim
        self.library_size = len(self.get_feature_names())

    def get_feature_names(self, hidden_dim: int = None, param_dim: int = None) -> List[str]:
        H = hidden_dim if hidden_dim is not None else self.hidden_dim
        P = param_dim if param_dim is not None else self.num_parameters
        names = []

        # 1. Base & Linear Terms
        names.append("1")
        for i in range(H):
            names.append(f"h_{i}")
        for j in range(P):
            names.append(f"beta_{j}" if P > 1 else "beta")

        # 2. High-Order Polynomials & Cross-Terms
        for i in range(H):
            names.append(f"h_{i}^2")
        for j in range(P):
            names.append(f"beta_{j}^2" if P > 1 else "beta^2")
        for i, k in itertools.combinations(range(H), 2):
            names.append(f"h_{i}*h_{k}")
        for j in range(P):
            p_name = f"beta_{j}" if P > 1 else "beta"
            for i in range(H):
                names.append(f"{p_name}*h_{i}")
        for j, k in itertools.combinations(range(P), 2):
            names.append(f"beta_{j}*beta_{k}")

        # 3. Trigonometric functions
        for i in range(H):
            names.append(f"sin(h_{i})")
            names.append(f"cos(h_{i})")

        # 4. Parameter-modulated non-linearities
        for j in range(P):
            p_name = f"beta_{j}" if P > 1 else "beta"
            for i in range(H):
                names.append(f"{p_name}*sin(h_{i})")
                names.append(f"{p_name}*cos(h_{i})")

        return names

    def get_library_size(self, hidden_dim: int = None, param_dim: int = None) -> int:
        return len(self.get_feature_names(hidden_dim, param_dim))

    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        """Args:
            hidden_states: [B, N, H] - Hidden states from operator
            parameters: [B, P] - Input parameters
        Returns:
            library: [B, N, L] - Candidate function library
        """
        B, N, H = hidden_states.shape
        P = parameters.shape[-1]
        params_exp = parameters.unsqueeze(1).expand(-1, N, -1)  # [B, N, P]

        terms = []

        # 1. Base & Linear
        bias = torch.ones(B, N, 1, device=hidden_states.device, dtype=hidden_states.dtype)
        terms.extend([bias, hidden_states, params_exp])

        # 2. Quadratic & Cross-terms
        terms.append(hidden_states ** 2)
        terms.append(params_exp ** 2)
        for i, k in itertools.combinations(range(H), 2):
            terms.append(hidden_states[:, :, i:i+1] * hidden_states[:, :, k:k+1])
        for j in range(P):
            terms.append(params_exp[:, :, j:j+1] * hidden_states)
        for j, k in itertools.combinations(range(P), 2):
            terms.append(params_exp[:, :, j:j+1] * params_exp[:, :, k:k+1])

        # 3. Trigonometric functions (batched across all hidden channels)
        sin_h = torch.sin(hidden_states)
        cos_h = torch.cos(hidden_states)
        for i in range(H):
            terms.append(sin_h[:, :, i:i+1])
            terms.append(cos_h[:, :, i:i+1])

        # 4. Parameter-modulated non-linearities
        for j in range(P):
            p_j = params_exp[:, :, j:j+1]
            mod_sin = p_j * sin_h
            mod_cos = p_j * cos_h
            for i in range(H):
                terms.append(mod_sin[:, :, i:i+1])
                terms.append(mod_cos[:, :, i:i+1])

        return torch.cat(terms, dim=-1)

class AdditiveLibrary(BaseLibrary):
    """
    Additive library: omits multiplicative cross-interactions between hidden states and parameters.
    Structural form: f(h(x)) + g(beta)
    """
    def __init__(self, order_states: int = 1, order_parameters: int = 1, num_variables: int = 1, num_parameters: int = 1, hidden_dim: int = 4, **kwargs):
        super().__init__()
        self.order_states = order_states
        self.order_parameters = order_parameters
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        self.hidden_dim = hidden_dim
        self.poly_helper = PolynomialLibrary(order_states=order_states, order_parameters=order_parameters,
                                             include_interactions=False, num_variables=num_variables,
                                             num_parameters=num_parameters, hidden_dim=hidden_dim)
        self.library_size = len(self.get_feature_names())

    def get_feature_names(self, hidden_dim: Optional[int] = None, param_dim: Optional[int] = None) -> List[str]:
        h_dim = self.hidden_dim if hidden_dim is None else hidden_dim
        p_dim = self.num_parameters if param_dim is None else param_dim
        state_names = [f"u{i+1}" for i in range(h_dim)]
        param_names = [f"p{i+1}" for i in range(p_dim)]
        
        # 1. Bias
        names = ["1"]
        # 2. Pure state terms (degrees 1..order_states)
        for d in range(1, self.order_states + 1):
            names.extend(self.poly_helper._generate_degree_feature_names(state_names, d))
        # 3. Pure parameter terms (degrees 1..order_parameters)
        for d in range(1, self.order_parameters + 1):
            names.extend(self.poly_helper._generate_degree_feature_names(param_names, d))
        return names

    def get_library_size(self, hidden_dim: Optional[int] = None, param_dim: Optional[int] = None) -> int:
        return len(self.get_feature_names(hidden_dim, param_dim))

    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        batch_size, spatial_size, hidden_dim = hidden_states.shape
        parameters_expanded = parameters.unsqueeze(1).expand(-1, spatial_size, -1)
        
        terms = [torch.ones(batch_size, spatial_size, 1, device=hidden_states.device, dtype=hidden_states.dtype)]
        for d in range(1, self.order_states + 1):
            terms.extend(self.poly_helper._generate_degree_terms(hidden_states, d))
        for d in range(1, self.order_parameters + 1):
            terms.extend(self.poly_helper._generate_degree_terms(parameters_expanded, d))
        return torch.cat(terms, dim=-1)


class HigherOrderLibrary(BaseLibrary):
    """
    Higher-order parameter dependence library.
    Excludes linear parameter dependence (beta) and only includes higher order (beta^k, k >= min_order_parameters).
    """
    def __init__(self, order_states: int = 1, min_order_parameters: int = 2, max_order_parameters: int = 2,
                 include_interactions: bool = True, num_variables: int = 1, num_parameters: int = 1,
                 hidden_dim: int = 4, **kwargs):
        super().__init__()
        self.order_states = order_states
        self.min_order_parameters = min_order_parameters
        self.max_order_parameters = max_order_parameters
        self.include_interactions = include_interactions
        self.num_variables = num_variables
        self.num_parameters = num_parameters
        self.hidden_dim = hidden_dim
        self.poly_helper = PolynomialLibrary(order_states=order_states, order_parameters=max_order_parameters,
                                             include_interactions=include_interactions, num_variables=num_variables,
                                             num_parameters=num_parameters, hidden_dim=hidden_dim)
        self.library_size = len(self.get_feature_names())

    def get_feature_names(self, hidden_dim: Optional[int] = None, param_dim: Optional[int] = None) -> List[str]:
        h_dim = self.hidden_dim if hidden_dim is None else hidden_dim
        p_dim = self.num_parameters if param_dim is None else param_dim
        state_names = [f"u{i+1}" for i in range(h_dim)]
        param_names = [f"p{i+1}" for i in range(p_dim)]
        
        states_features = ["1"]
        for d in range(1, self.order_states + 1):
            states_features.extend(self.poly_helper._generate_degree_feature_names(state_names, d))
            
        params_features = []
        for d in range(self.min_order_parameters, self.max_order_parameters + 1):
            params_features.extend(self.poly_helper._generate_degree_feature_names(param_names, d))
            
        if self.include_interactions:
            combined = []
            for s in states_features:
                for p in ["1"] + params_features:
                    if s == "1" and p == "1":
                        combined.append("1")
                    elif s == "1":
                        combined.append(p)
                    elif p == "1":
                        combined.append(s)
                    else:
                        combined.append(f"{s}*{p}")
            return combined
        else:
            return states_features + params_features

    def get_library_size(self, hidden_dim: Optional[int] = None, param_dim: Optional[int] = None) -> int:
        return len(self.get_feature_names(hidden_dim, param_dim))

    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        batch_size, spatial_size, hidden_dim = hidden_states.shape
        parameters_expanded = parameters.unsqueeze(1).expand(-1, spatial_size, -1)
        
        state_terms = [torch.ones(batch_size, spatial_size, 1, device=hidden_states.device, dtype=hidden_states.dtype)]
        for d in range(1, self.order_states + 1):
            state_terms.extend(self.poly_helper._generate_degree_terms(hidden_states, d))
            
        param_terms = []
        for d in range(self.min_order_parameters, self.max_order_parameters + 1):
            param_terms.extend(self.poly_helper._generate_degree_terms(parameters_expanded, d))
            
        if self.include_interactions:
            param_all = [torch.ones(batch_size, spatial_size, 1, device=hidden_states.device, dtype=hidden_states.dtype)] + param_terms
            terms = []
            for s in state_terms:
                for p in param_all:
                    if s is state_terms[0] and p is param_all[0]:
                        terms.append(torch.ones(batch_size, spatial_size, 1, device=hidden_states.device, dtype=hidden_states.dtype))
                    else:
                        terms.append(s * p)
            return torch.cat(terms, dim=-1)
        else:
            return torch.cat(state_terms + param_terms, dim=-1)


class BilinearFusion(nn.Module):
    """
    Bilinear fusion baseline. 
    A dense, learned multiplicative interaction between hidden states and parameters.
    Replaces both the candidate library and the sparse regression matrix.
    """
    def __init__(self, 
                 hidden_dim: int = 2, 
                 num_parameters: int = 1, 
                 output_dim: int = 1,
                 hidden_dim_H: Optional[int] = None,
                 param_dim_P: Optional[int] = None,
                 **kwargs):
        super().__init__()
        H = hidden_dim if hidden_dim_H is None else hidden_dim_H
        P = num_parameters if param_dim_P is None else param_dim_P
        self.hidden_dim = H
        self.num_parameters = P
        self.output_dim = output_dim
        
        # PyTorch's built-in Bilinear layer 
        # Computes: Output = x1 @ W @ x2 + b
        self.bilinear = nn.Bilinear(
            in1_features=H, 
            in2_features=P, 
            out_features=output_dim,
            bias=True
        )

    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, N, H]
        # parameters: [B, P]
        batch_size, spatial_size, _ = hidden_states.shape
        
        # Broadcast parameters across the spatial dimension
        parameters_expanded = parameters.unsqueeze(1).expand(-1, spatial_size, -1)  # [B, N, P]
        
        # The Bilinear layer naturally handles the matching spatial dimensions
        delta_u = self.bilinear(hidden_states, parameters_expanded)  # [B, N, output_dim]
        
        return delta_u


class MLPFusion(nn.Module):
    """
    MLP fusion baseline.
    An unconstrained, non-linear neural network that learns arbitrary interactions
    between the hidden states and the parameters.
    """
    def __init__(self, 
                 hidden_dim_H: Optional[int] = None, 
                 param_dim_P: Optional[int] = None, 
                 mlp_hidden_dim: int = 16, 
                 output_dim: int = 1,
                 hidden_dim: Optional[int] = None,
                 num_parameters: Optional[int] = None,
                 **kwargs):
        super().__init__()
        H = hidden_dim if hidden_dim_H is None else hidden_dim_H
        P = num_parameters if param_dim_P is None else param_dim_P
        self.hidden_dim = H
        self.num_parameters = P
        self.output_dim = output_dim
        
        input_dim = H + P
        
        # A standard small MLP. GELU is heavily preferred in PDE operators over ReLU.
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, output_dim)
        )

    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, N, H]
        # parameters: [B, P]
        batch_size, spatial_size, _ = hidden_states.shape
        # Broadcast parameters across the spatial dimension
        parameters_expanded = parameters.unsqueeze(1).expand(-1, spatial_size, -1)  # [B, N, P]
        # Concatenate along the feature dimension
        z = torch.cat([hidden_states, parameters_expanded], dim=-1)  # [B, N, H + P]
        # Pass through the non-linear network
        delta_u = self.mlp(z)  # [B, N, output_dim]
        return delta_u


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention fusion baseline.
    Treats spatial hidden states as queries and projected parameters as keys and values.
    """
    def __init__(self, 
                 hidden_dim_H: Optional[int] = None, 
                 param_dim_P: Optional[int] = None, 
                 output_dim: int = 1, 
                 num_heads: int = 1,
                 hidden_dim: Optional[int] = None,
                 num_parameters: Optional[int] = None,
                 **kwargs):
        super().__init__()
        H = hidden_dim if hidden_dim_H is None else hidden_dim_H
        P = num_parameters if param_dim_P is None else param_dim_P
        self.hidden_dim = H
        self.num_parameters = P
        self.output_dim = output_dim
        
        # Project each parameter feature individually
        self.param_projs = nn.ModuleList([
            nn.Linear(1, H) for _ in range(P)
        ])
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=H, 
            num_heads=num_heads, 
            batch_first=True
        )
        self.output_proj = nn.Linear(H, output_dim)

    def forward(self, hidden_states: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, N, H]
        # parameters: [B, P]
        
        # Project each parameter to shape [B, 1, H] and stack them along the sequence dimension
        # Resulting shape: [B, P, H]
        kv_tokens = []
        for i in range(self.num_parameters):
            p_i = parameters[:, i:i+1]  # [B, 1]
            token_i = self.param_projs[i](p_i).unsqueeze(1)  # [B, 1, H]
            kv_tokens.append(token_i)
        kv_sequence = torch.cat(kv_tokens, dim=1)  # [B, P, H]
        
        # Query = spatial hidden states [B, N, H]
        # Key & Value = parameter sequence [B, P, H]
        attended_features, _ = self.cross_attention(
            query=hidden_states, 
            key=kv_sequence, 
            value=kv_sequence
        )
        
        fused_states = hidden_states + attended_features
        delta_u = self.output_proj(fused_states)
        return delta_u
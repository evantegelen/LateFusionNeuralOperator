
from typing import Any, Dict
from torch.utils.data import Dataset
import torch

class FullTrajectoryDataset(Dataset):
    "This dataset returns full trajectories of states for each sample, along with parameters and spatial coordinates. It is intended for validation/testing where we want to evaluate on entire trajectories."

    def __init__(self, data: Dict, equation_name: str):
        """
        Args:
            data (dict): Preprocessed data dictionary containing 'states', 'parameter', 't', 'x', and optionally 'y'.
            equation_name (str): Name of the equation that is loaded (e.g., 'advection', 'burgers', 'diffusion_reaction').
        """

        self.equation_name = equation_name
        self.data = data

        #Set dimension based on the shape of states
        if self.data['states'].ndim == 4:
            self.dimension = 1
        elif self.data['states'].ndim == 5:
            self.dimension = 2
        else:
            raise ValueError(f"Unsupported number of dimensions for states: {self.data['states'].ndim}")
    
        if self.dimension == 2:
            self.grid = self._create_2d_grid()

    def _create_2d_grid(self):
        """Pre-compute 2D coordinate grid"""
        x = self.data['x']  # [X]
        y = self.data['y']  # [Y]
        x_mesh, y_mesh = torch.meshgrid(x, y, indexing='ij')  # [X, Y], [X, Y]
        grid = torch.stack([x_mesh, y_mesh], dim=-1)   
        return grid  
        
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return self.data['states'].shape[0]
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a single sample from the dataset, with timing prints to locate slow parts."""
        
        states = self.data['states'][idx]
        parameter = self.data['parameter'][idx]

        if self.dimension == 1:
            sample = {
            'state': states,
            'parameter': parameter,
            't': self.data['t'],
            'x': self.data['x']
            }
        elif self.dimension == 2:
            sample = {
            'state': states,
            'parameter': parameter,
            't': self.data['t'],
            'x': self.grid,
            }
        return sample
    
class StepwiseDataset(Dataset):
    "This dataset returns pairs of consecutive time steps (u_t, u_{t+1}) for each trajectory, along with parameters and spatial coordinates. It is intended for training where we want to learn the stepwise dynamics."

    def __init__(self, data: Dict, equation_name: str, history: int = 1):
        """
        Args:
            data (dict): Preprocessed data dictionary containing 'states', 'parameter', 't', 'x', and optionally 'y'.
            equation_name (str): Name of the equation that is loaded (e.g., 'advection', 'burgers', 'diffusion_reaction').
        """

        self.equation_name = equation_name
        self.data = data

        self.history = history  # Number of past time steps to include in the input (e.g., history=2 means input will be [u_{t-1}, u_t] to predict u_{t+1})
        if self.history < 1:
            raise ValueError(f"History must be at least 1, got {self.history}")
        
        # Set dimension based on the shape of states
        if self.data['states'].ndim == 4:
            self.dimension = 1
        elif self.data['states'].ndim == 5:
            self.dimension = 2
        else:
            raise ValueError(f"Unsupported number of dimensions for states: {self.data['states'].ndim}")
        
        if self.dimension == 2:
            self.grid = self._create_2d_grid()

        self.n_trajectories = self.data['states'].shape[0]
        self.n_time_steps = self.data['states'].shape[1]
        self.n_steps_per_trajectory = self.n_time_steps - self.history
        self._create_index_mapping()
        
    def _create_2d_grid(self):
        """Pre-compute 2D coordinate grid"""
        x = self.data['x']  # [X]
        y = self.data['y']  # [Y]
        x_mesh, y_mesh = torch.meshgrid(x, y, indexing='ij')  # [X, Y], [X, Y]
        grid = torch.stack([x_mesh, y_mesh], dim=-1)   
        return grid 
    
    def _create_index_mapping(self):
        """Create a mapping from dataset index to (trajectory index, time index) pairs for efficient retrieval of time step pairs across all trajectories."""
        self.index_mapping = []
        for traj_idx in range(self.n_trajectories):
            for time_idx in range(self.n_steps_per_trajectory):
                self.index_mapping.append((traj_idx, time_idx))

    def __len__(self) -> int:
        """Return the total number of time step pairs across all trajectories."""
        return len(self.index_mapping)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        traj_idx, time_idx = self.index_mapping[idx]

        input_window = self.data['states'][traj_idx, time_idx : time_idx + self.history]
        target_state = self.data['states'][traj_idx, time_idx + self.history]
        parameter = self.data['parameter'][traj_idx]

        # Flatten history into channels
        if self.dimension == 1:
            # input_window: [H, X, V] -> [X, H*V]
            input_state = input_window.permute(1, 0, 2).contiguous().reshape(input_window.shape[1], -1)

            sample = {
                'input_state': input_state,
                'target_state': target_state,
                'parameter': parameter,
                'x': self.data['x'],
            }
        else:
            # input_window: [H, X, Y, V] -> [X, Y, H*V]
            input_state = input_window.permute(1, 2, 0, 3).contiguous().reshape(
                input_window.shape[1], input_window.shape[2], -1
            )
            sample = {
                'input_state': input_state,
                'target_state': target_state,
                'parameter': parameter,
                'x': self.grid,
            }
        return sample
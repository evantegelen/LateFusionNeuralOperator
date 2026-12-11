import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional
from pytorch_lightning import LightningDataModule
from .equation_dataset import FullTrajectoryDataset, StepwiseDataset

class EquationModule(LightningDataModule):
    def __init__(self, 
                 data_dir: str, 
                 equation: str,
                 batch_size_train: int = 100, 
                 batch_size_test: int = 10,
                 num_workers: int = 4,
                 train_val_split: float = 0.9,
                 seed: int = 42,
                 history: int = 1,):
        super().__init__()

        self.equation = equation
        self.data_dir = data_dir
        self.batch_size_train = batch_size_train
        self.batch_size_test = batch_size_test
        self.num_workers = num_workers
        self.train_val_split = train_val_split
        self.seed = seed
        self.history = history
        self.save_hyperparameters()

    def setup(self, stage: Optional[str] = None):

        data_path = Path(self.data_dir)
        train_data = torch.load(data_path / 'data_train.pt')

        # Determine number of samples (assume first dimension of a tensor field like 'states')
        n_samples = train_data['states'].shape[0]
        split_idx = int(self.train_val_split * n_samples)

        # Only split 'states' and 'parameter'; keep other items as-is
        train_split = {}
        val_split = {}
        for k, v in train_data.items():
            if k in ("states", "parameter"):
                train_split[k] = v[:split_idx, ...]
                val_split[k] = v[split_idx:, ...]
            else:
                train_split[k] = v
                val_split[k] = v

        # Create datasets: stepwise for training, full-trajectory for validation
        self.train_dataset = StepwiseDataset(
            train_split,
            self.equation,
            history=self.history,
        )
        self.val_dataset = FullTrajectoryDataset(
            val_split,
            self.equation,
        )
        test_id_data = torch.load(data_path / 'data_test_id.pt')
        self.test_id_dataset = FullTrajectoryDataset(
            test_id_data,
            self.equation,
        )
        # Load single OD test set
        od_data = torch.load(data_path / 'data_test_od.pt')
        self.test_od_dataset = FullTrajectoryDataset(
            od_data,
            self.equation,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size_train, 
            shuffle=True, 
            num_workers=self.num_workers,
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size_test,
            shuffle=False,
            num_workers=self.num_workers,
        )
    
    def test_dataloader(self):
        # Return test_id as the main test dataloader
        return DataLoader(
            self.test_id_dataset,
            batch_size=self.batch_size_test,
            shuffle=False,
            num_workers=self.num_workers,
        )
                
    def get_test_od_dataloaders(self):
        return  DataLoader(
                self.test_od_dataset, 
                batch_size=self.batch_size_test,
                shuffle=False, 
                num_workers=self.num_workers
            )


    
import lightning as L
from torch_geometric.data import DataLoader
from typing import Optional
import hydra
from omegaconf import ValueNode, DictConfig


class XRDDataModule(L.LightningDataModule):
    def __init__(self, datasets: DictConfig, num_workers: ValueNode, batch_size: ValueNode):
        super().__init__()
        self.datasets = datasets
        self.num_workers = num_workers
        self.batch_size = batch_size


    def setup(self, stage: Optional[str] = None):

        if stage is None or stage == "fit":
            # Create train dataset first to get its size
            self.train_dataset = hydra.utils.instantiate(
                self.datasets.train,
                split='train',
                global_id_offset=0
            )
            N_train = len(self.train_dataset)

            # Create valid dataset with offset
            self.val_dataset = hydra.utils.instantiate(
                self.datasets.valid,
                split='valid',
                global_id_offset=N_train
            )

        if stage is None or stage == "test":
            # For test, we need to know train and valid sizes
            # If not already loaded, load them temporarily
            if not hasattr(self, 'train_dataset'):
                temp_train = hydra.utils.instantiate(
                    self.datasets.train,
                    split='train',
                    global_id_offset=0
                )
                N_train = len(temp_train)
            else:
                N_train = len(self.train_dataset)

            if not hasattr(self, 'val_dataset'):
                temp_valid = hydra.utils.instantiate(
                    self.datasets.valid,
                    split='valid',
                    global_id_offset=N_train
                )
                N_valid = len(temp_valid)
            else:
                N_valid = len(self.val_dataset)

            self.test_dataset = hydra.utils.instantiate(
                self.datasets.test,
                split='test',
                global_id_offset=N_train + N_valid
            )


    def train_dataloader(self, shuffle = True):
        return DataLoader(self.train_dataset, shuffle=shuffle, batch_size=self.batch_size, num_workers=self.num_workers)

    def val_dataloader(self, shuffle = False):
        return DataLoader(self.val_dataset, shuffle=shuffle, batch_size=self.batch_size, num_workers=self.num_workers)

    def test_dataloader(self, shuffle = False):
        return DataLoader(self.test_dataset, shuffle=shuffle, batch_size=self.batch_size,num_workers=self.num_workers)
    
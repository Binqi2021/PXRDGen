import torch
from omegaconf import ValueNode
from torch.utils.data import Dataset
from torch_geometric.data import Data

class XRDDataset(Dataset):
    def __init__(self, save_path: ValueNode, split: str = 'train', global_id_offset: int = 0):
        """
        Args:
            save_path: Path to .pt file
            split: 'train', 'valid', or 'test'
            global_id_offset: Offset for global sample IDs (for self-exclusion)
                - train: 0
                - valid: N_train
                - test: N_train + N_valid
        """
        self.cached_data = torch.load(save_path)
        self.split = split
        self.global_id_offset = global_id_offset

    def __len__(self):
        return len(self.cached_data)

    def __getitem__(self, index):
        data_dict = self.cached_data[index]
        (frac_coords, atom_types, lengths, angles, num_atoms) = data_dict['graph_arrays']
        xrd_array = data_dict['xrd_array']
        data = Data(
            id = index,
            sample_id = self.global_id_offset + index,  # Global sample ID for self-exclusion
            frac_coords=torch.Tensor(frac_coords),
            atom_types=torch.LongTensor(atom_types),
            lengths=torch.Tensor(lengths).view(1, -1),
            angles=torch.Tensor(angles).view(1, -1),
            num_atoms=num_atoms,
            num_nodes=num_atoms,
            xrd_array=(torch.Tensor(xrd_array)[:-1]).view(1, -1),
        )
        return data

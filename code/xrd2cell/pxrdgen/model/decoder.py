import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self, latent_dim=256, time_dim=256, hidden_dim1=512, hidden_dim2=256, fc_num_layers=5):
        super().__init__()

        # Input dimension: time_dim + 9 (lattice_ips) + latent_dim = 521
        input_dim = latent_dim + time_dim + 9

        mods = [nn.Linear(input_dim, hidden_dim1), nn.ReLU()]
        mods += [nn.Linear(hidden_dim1, hidden_dim2), nn.ReLU()]
        for i in range(fc_num_layers):
            mods += [nn.Linear(hidden_dim2, hidden_dim2), nn.ReLU()]
        mods += [nn.Linear(hidden_dim2, 9)]
        self.mlp = nn.Sequential(*mods)

    def forward(self, t, lattices, encoded_xrd):
        # t (bs, time_dim), lattices (bs, 3, 3), encoded_xrd (bs, latent_dim)
        lattice_ips = lattices @ lattices.transpose(-1,-2)
        lattice_ips_flatten = lattice_ips.view(-1, 9)

        input = torch.cat((t, lattice_ips_flatten, encoded_xrd), dim=1)

        lattice_out = self.mlp(input)
        lattice_out = lattice_out.view(-1, 3, 3)
        lattice_out = torch.einsum('bij,bjk->bik', lattice_out, lattices)

        return lattice_out


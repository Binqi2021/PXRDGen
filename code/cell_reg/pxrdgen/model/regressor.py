import torch
import torch.nn as nn
import torch.nn.functional as F
import hydra
import lightning as L
from pathlib import Path


class BaseModule(L.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.save_hyperparameters()

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(
            self.hparams.optim.optimizer, params=self.parameters(), _convert_="partial"
        )
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        scheduler = hydra.utils.instantiate(
            self.hparams.optim.lr_scheduler, optimizer=opt
        )
        return {"optimizer": opt, "lr_scheduler": scheduler, "monitor": "val_loss"}


class CellRegressor(BaseModule):
    """Direct regression: XRD -> 6 lattice parameters (a, b, c, alpha, beta, gamma)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.encoder = hydra.utils.instantiate(self.hparams.encoder_xrd)
        self._load_encoder_ckpt(self.encoder, self.hparams.ckpt_path + self.hparams.encoder_xrd_ckpt)

        if self.hparams.get('encoder_xrd_fix', True):
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        latent_dim = self.hparams.latent_dim
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6),
        )

    def _load_encoder_ckpt(self, encoder, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu')
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
            encoder_state = {
                k.replace('xrd_encoder.', ''): v
                for k, v in state_dict.items()
                if k.startswith('xrd_encoder.')
            }
            if len(encoder_state) == 0:
                encoder_state = state_dict
            encoder.load_state_dict(encoder_state)
        else:
            encoder.load_state_dict(ckpt)

    def forward(self, batch):
        xrd = batch.xrd_array  # (B, 7500)
        z = self.encoder(xrd)  # (B, latent_dim)
        pred = self.head(z)    # (B, 6): [a, b, c, alpha, beta, gamma]
        return pred

    def _compute_loss(self, batch):
        pred = self(batch)                          # (B, 6)
        target = torch.cat([batch.lengths.view(-1, 3), batch.angles.view(-1, 3)], dim=-1)  # (B, 6)
        return F.mse_loss(pred, target)

    def training_step(self, batch, batch_idx):
        loss = self._compute_loss(batch)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._compute_loss(batch)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        loss = self._compute_loss(batch)
        self.log('test_loss', loss)
        return loss

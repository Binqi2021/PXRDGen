import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import hydra
import lightning as L
from tqdm import tqdm
from pathlib import Path
from pxrdgen.model.diff_utils import lattice_params_to_matrix_torch



class BaseModule(L.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        # populate self.hparams with args and kwargs automagically!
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


### Model definition

class SinusoidalTimeEmbeddings(nn.Module):
    """ Attention is all you need. """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings



class LFlow(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # RAG parameters
        self.use_retrieval = self.hparams.get('use_retrieval', False)

        self.decoder = hydra.utils.instantiate(self.hparams.decoder, latent_dim = self.hparams.time_dim, _recursive_=False)
        self.timesteps = self.hparams.timesteps
        self.time_dim = self.hparams.time_dim
        self.time_embedding = SinusoidalTimeEmbeddings(self.time_dim)
        self.xrd_encoder = hydra.utils.instantiate(self.hparams.encoder_xrd)
        encoder_xrd_ckpt = self.hparams.ckpt_path + self.hparams.encoder_xrd_ckpt
        self._load_encoder_ckpt(self.xrd_encoder, encoder_xrd_ckpt)

        # Always freeze encoder to maintain consistent embedding space
        self.xrd_encoder.eval()
        for para in self.xrd_encoder.parameters():
            para.requires_grad = False

        # Initialize RAG components
        if self.use_retrieval:
            retrieval_db_path = self.hparams.get('retrieval_db_path', None)
            assert retrieval_db_path is not None, "retrieval_db_path required when use_retrieval=True"

            # Check if retrieval DB exists
            db_path = Path(retrieval_db_path)
            if not db_path.exists():
                raise FileNotFoundError(
                    f"Retrieval database not found at: {retrieval_db_path}\n"
                    f"Please build the database first using:\n"
                    f"  cd code/xrd2cell && export PXRDGEN_WORKPATH=$PWD\n"
                    f"  python scripts/build_retrieval_index.py \\\n"
                    f"    --xrd_encoder_ckpt pre_ckpt/CL_CNN_0_05.ckpt \\\n"
                    f"    --cl_model_ckpt pre_ckpt/CL_full_model.ckpt \\\n"
                    f"    --train_data data/mp20/train.pt \\\n"
                    f"    --valid_data data/mp20/valid.pt \\\n"
                    f"    --test_data data/mp20/test.pt \\\n"
                    f"    --output_dir {retrieval_db_path} \\\n"
                    f"    --metric cosine"
                )

            from pxrdgen.retrieval.retriever import XRDRetriever

            retrieval_k = self.hparams.get('retrieval_k', 3)  # Default Top-3
            self.retriever = XRDRetriever(db_path=retrieval_db_path, k=retrieval_k)

            # Initialize fusion module
            self.fusion = hydra.utils.instantiate(self.hparams.fusion)

            print(f"✓ RAG mode enabled with retrieval DB: {retrieval_db_path}")
            print(f"  - Retrieval Top-K: {retrieval_k}")
            print(f"  - XRD encoder (frozen): {encoder_xrd_ckpt}")
            print(f"  - Fusion module: {self.fusion.__class__.__name__}")


    def uniform_sample_t(self, batch_size, device):
        ts = np.random.choice(np.arange(1, self.timesteps+1), batch_size)
        return torch.from_numpy(ts).to(device)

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

    @staticmethod
    def _normalize_embedding(encoded_xrd):
        return encoded_xrd / encoded_xrd.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _encode_xrd_for_retrieval(self, xrd_array):
        # Use the same frozen encoder for both task and retrieval
        self.xrd_encoder.eval()
        with torch.no_grad():
            encoded = self.xrd_encoder(xrd_array)
            encoded = self._normalize_embedding(encoded)
        return encoded

    def _decode_lattice(self, time_emb, lattices, encoded_xrd):
        return self.decoder(time_emb, lattices, encoded_xrd)


    def forward(self, batch):

        # Frozen XRD encoder (shared for task and retrieval)
        encoded_xrd = self.xrd_encoder(batch.xrd_array)
        encoded_xrd = self._normalize_embedding(encoded_xrd)

        # RAG retrieval and fusion
        gate_weights = None
        top1_sim = None
        if self.use_retrieval:
            # Use same frozen encoder for retrieval query
            query_embedding = self._encode_xrd_for_retrieval(batch.xrd_array)

            # Self-exclusion during training
            exclude_ids = batch.sample_id if hasattr(batch, 'sample_id') else None
            if exclude_ids is not None:
                _, similarities, indices, valid_mask = \
                    self.retriever.retrieve_with_exclusion(query_embedding, exclude_ids)
            else:
                _, similarities, indices = \
                    self.retriever.retrieve(query_embedding)
                valid_mask = None

            top1_sim = similarities[:, 0]  # (B,) - top-1 cosine similarity

            # Load retrieved data (lattices + structure embeddings)
            retrieved_data = self.retriever.get_retrieved_data(indices)

            # Adaptive fusion
            encoded_xrd, gate_weights = self.fusion(encoded_xrd, retrieved_data, similarities, valid_mask)

        batch_size = batch.num_graphs
        times = self.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)
        c1 = times / self.timesteps
        c0 = 1 - c1

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        rand_l = torch.randn_like(lattices) # x0
        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l
        pred_l = self._decode_lattice(time_emb, input_lattice, encoded_xrd)

        loss = F.mse_loss(pred_l, rand_l)

        return loss, gate_weights, top1_sim


    @torch.no_grad()
    def sample(self, batch, infer_timesteps=200):

        # Frozen XRD encoder
        encoded_xrd = self.xrd_encoder(batch.xrd_array)
        encoded_xrd = self._normalize_embedding(encoded_xrd)

        # RAG retrieval and fusion (no self-exclusion during inference)
        if self.use_retrieval:
            query_embedding = self._encode_xrd_for_retrieval(batch.xrd_array)
            _, similarities, indices = self.retriever.retrieve(query_embedding)

            # Load retrieved data (lattices + structure embeddings)
            retrieved_data = self.retriever.get_retrieved_data(indices)

            # Adaptive fusion (no valid_mask during inference)
            encoded_xrd, _ = self.fusion(encoded_xrd, retrieved_data, similarities, valid_mask=None)

        batch_size = batch.num_graphs

        l_T = torch.randn([batch_size, 3, 3]).to(self.device)

        assert self.timesteps % infer_timesteps == 0

        mult = self.timesteps // infer_timesteps

        time_start = self.timesteps - mult

        traj = {time_start : l_T}


        for t in tqdm(range(time_start, 0, -mult)):

            times = torch.full((batch_size, ), t, device = self.device)
            time_emb = self.time_embedding(times)

            l_t = traj[t]
            pred_l = self._decode_lattice(time_emb, l_t, encoded_xrd)
            step_size = 1. / infer_timesteps
            l_t_minus_1 = l_t - step_size * (pred_l - l_t) / (1. - t / self.timesteps)

            traj[t - mult] = l_t_minus_1

        tar = traj[0]

        return tar
        

    def training_step(self, batch, batch_idx):
            loss, gate_weights, top1_sim = self(batch)
            self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)

            if gate_weights is not None:
                self.log('train/gate_mean', gate_weights.mean())
                self.log('train/gate_std', gate_weights.std())
                self.log('train/gate_min', gate_weights.min())
                self.log('train/gate_max', gate_weights.max())

            if top1_sim is not None:
                self.log('train/top1_sim_mean', top1_sim.mean())

            if self.use_retrieval and hasattr(self, 'fusion'):
                self.log('train/confidence_threshold', self.fusion.confidence_threshold)

            return loss

    def validation_step(self, batch, batch_idx):
        loss, gate_weights, top1_sim = self(batch)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True)

        if gate_weights is not None:
            self.log('val/gate_mean', gate_weights.mean(), on_step=False, on_epoch=True)
            self.log('val/gate_std', gate_weights.std(), on_step=False, on_epoch=True)

        if top1_sim is not None:
            self.log('val/top1_sim_mean', top1_sim.mean(), on_step=False, on_epoch=True)

        return loss

    def test_step(self, batch, batch_idx):
        loss, _, _ = self(batch)
        self.log('test_loss', loss)
        return loss

    

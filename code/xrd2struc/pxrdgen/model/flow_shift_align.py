import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Any, Optional, Tuple, Dict
import hydra
import lightning as L
from torch_scatter import scatter
from tqdm import tqdm
from pxrdgen.model.diff_utils import lattice_params_to_matrix_torch
from collections import OrderedDict
from scipy.optimize import linear_sum_assignment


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



class CSPFlow(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        
        self.decoder = hydra.utils.instantiate(self.hparams.decoder, latent_dim = self.hparams.time_dim * 2, _recursive_=False)
        self.timesteps = self.hparams.timesteps
        self.time_dim = self.hparams.time_dim
        self.time_embedding = SinusoidalTimeEmbeddings(self.time_dim)
        self.align = self.hparams.align
        self.keep_lattice = self.hparams.cost_lattice < 1e-5

        self.xrd_encoder = hydra.utils.instantiate(self.hparams.encoder_xrd)
        ckpt_fix = self.hparams.encoder_xrd_fix
        if ckpt_fix != 'None':
            encoder_xrd_ckpt = self.hparams.ckpt_path + self.hparams.encoder_xrd_ckpt
            self.xrd_encoder.load_state_dict(torch.load(encoder_xrd_ckpt))
            print('Encoder_xrd loads ckpt: %s and fix %s' %(encoder_xrd_ckpt, ckpt_fix))
            if ckpt_fix:
                self.xrd_encoder.eval()
                for para in self.xrd_encoder.parameters():
                    para.requires_grad = False
        else:
            print('Encoder_xrd loads nothing')


    def clip_loss(self, loss):
        
        if torch.isinf(loss) or torch.isnan(loss):
            return torch.zeros_like(loss)
        return loss

    def get_decoder_state_dict(self, ori_state_dict):

        new_dict = OrderedDict()
        for k,v in ori_state_dict.items():
            if k.startswith('decoder'):
                new_dict[k[8:]] = v

        return new_dict

    def uniform_sample_t(self, batch_size, device):
        ts = np.random.choice(np.arange(1, self.timesteps+1), batch_size)
        return torch.from_numpy(ts).to(device)

    def de_translation(self, coord_shift, batch_idx):

        graph_shift = scatter(coord_shift, batch_idx, reduce='mean', dim=0)
        return coord_shift - graph_shift[batch_idx]


    @torch.no_grad()
    def lap(self, f1, f2, types, num_atoms, batch):

        optimal_delta_f = self.find_opt_f1_minus_f2(f1, f2)
        optimal_delta_f = self.de_translation(optimal_delta_f, batch)
        optimal_f1 = (f2 + optimal_delta_f) % 1.
        if not self.align:
            return optimal_f1


        atoms_end = torch.cumsum(num_atoms, dim=0)
        atoms_begin = torch.zeros_like(num_atoms)
        atoms_begin[1:] = atoms_end[:-1]
        final_f1 = []

        for st, ed in zip(atoms_begin, atoms_end):
            types_crys = types[st:ed]
            f1_crys = optimal_f1[st:ed].unsqueeze(0)
            f2_crys = f2[st:ed].unsqueeze(1)

            mask = (types_crys.unsqueeze(1) != types_crys.unsqueeze(0)).float()
            dist = self.find_opt_f1_minus_f2(f1_crys, f2_crys).norm(dim=-1)
            dist = dist * (1 - mask) + 100. * mask
            dist = dist.detach().cpu().numpy()
            assignment = linear_sum_assignment(dist)[1].astype(np.int32)
            f1_crys_new = f1_crys[0][assignment]

            final_f1.append(f1_crys_new)
        return torch.cat(final_f1, dim=0)

    def find_opt_f1_minus_f2(self, f1, f2):

        p = 2 * math.pi
        return torch.atan2(torch.sin((f1 - f2)*p), torch.cos((f1 - f2)*p)) / p


    def forward(self, batch):


        batch_size = batch.num_graphs
        times = self.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        c1 = times / self.timesteps
        c0 = 1 - c1


        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords # x1

        rand_l, rand_x = torch.randn_like(lattices), torch.rand_like(frac_coords) # x0

        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l
        if self.keep_lattice:
            input_lattice = lattices

        optimal_rand_x = self.lap(rand_x, frac_coords, batch.atom_types, batch.num_atoms, batch.batch)

        
        optimal_delta_f = self.find_opt_f1_minus_f2(optimal_rand_x, frac_coords)

        optimal_delta_f = self.de_translation(optimal_delta_f, batch.batch)

        c1_per_atom = c1.repeat_interleave(batch.num_atoms)[:, None]

        input_frac_coords = (frac_coords + c1_per_atom * optimal_delta_f) % 1.  # xt = exp_x1 (t log_x1 (x0))

        encoded_xrd = self.xrd_encoder(batch.xrd_array)
        encoded_xrd = encoded_xrd/encoded_xrd.norm(dim=-1, keepdim=True)
        pred_l, pred_x = self.decoder(time_emb, batch.atom_types, input_frac_coords, input_lattice, batch.num_atoms, batch.batch, encoded_xrd)

        pred_x = self.de_translation(pred_x, batch.batch)

        tar_x = -optimal_delta_f    # d_xt


        loss_lattice = F.mse_loss(pred_l, rand_l)
        loss_coord = F.mse_loss(pred_x, tar_x)

        loss_lattice = self.clip_loss(loss_lattice)
        loss_coord = self.clip_loss(loss_coord)


        loss = (
            self.hparams.cost_lattice * loss_lattice +
            self.hparams.cost_coord * loss_coord)

        return {
            'loss' : loss,
            'loss_lattice' : loss_lattice,
            'loss_coord' : loss_coord
        }


    @torch.no_grad()
    def sample(self, batch, diff_ratio = 1.0, step_lr = 5, infer_timesteps=200):


        batch_size = batch.num_graphs
        encoded_xrd = self.xrd_encoder(batch.xrd_array)
        encoded_xrd = encoded_xrd/encoded_xrd.norm(dim=-1, keepdim=True)

        l_T, x_T = torch.randn([batch_size, 3, 3]).to(self.device), torch.rand([batch.num_nodes, 3]).to(self.device)
        if self.keep_lattice:
            l_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        assert self.timesteps % infer_timesteps == 0

        mult = self.timesteps // infer_timesteps

        time_start = self.timesteps - mult

        traj = {time_start : {
            'num_atoms' : batch.num_atoms,
            'atom_types' : batch.atom_types,
            'frac_coords' : x_T % 1.,
            'lattices' : l_T
        }}


        for t in tqdm(range(time_start, 0, -mult)):

            times = torch.full((batch_size, ), t, device = self.device)

            time_emb = self.time_embedding(times)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']



            pred_l, pred_x = self.decoder(time_emb, batch.atom_types, x_t, l_t, batch.num_atoms, batch.batch, encoded_xrd)


            pred_x = self.de_translation(pred_x, batch.batch)

            step_size = 1. / infer_timesteps

            x_t_minus_1 = x_t + step_size * pred_x * (1 + step_lr * (1 - t / self.timesteps))

            l_t_minus_1 = l_t - step_size * (pred_l - l_t) / (1. - t / self.timesteps) if not self.keep_lattice else l_t




            traj[t - mult] = {
                'num_atoms' : batch.num_atoms,
                'atom_types' : batch.atom_types,
                'frac_coords' : x_t_minus_1 % 1.,
                'lattices' : l_t_minus_1              
            }

        # traj_stack = {
        #     'num_atoms' : batch.num_atoms,
        #     'atom_types' : batch.atom_types,
        #     'all_frac_coords' : torch.stack([traj[i]['frac_coords'] for i in range(time_start, -1, -mult)]),
        #     'all_lattices' : torch.stack([traj[i]['lattices'] for i in range(time_start, -1, -mult)])
        # }

        tar = traj[0]

        return tar
        # return tar, traj_stack


    @torch.no_grad()
    def sample_given_initial_cell(self, batch, initial_cell, step_lr = 5, infer_timesteps=200):


        batch_size = batch.num_graphs
        encoded_xrd = self.xrd_encoder(batch.xrd_array)
        encoded_xrd = encoded_xrd/encoded_xrd.norm(dim=-1, keepdim=True)

        l_T, x_T = torch.randn([batch_size, 3, 3]).to(self.device), torch.rand([batch.num_nodes, 3]).to(self.device)
        if self.keep_lattice:
            l_T = lattice_params_to_matrix_torch(initial_cell[:,:3], initial_cell[:,3:6])

        assert self.timesteps % infer_timesteps == 0

        mult = self.timesteps // infer_timesteps

        time_start = self.timesteps - mult

        traj = {time_start : {
            'num_atoms' : batch.num_atoms,
            'atom_types' : batch.atom_types,
            'frac_coords' : x_T % 1.,
            'lattices' : l_T
        }}


        for t in tqdm(range(time_start, 0, -mult)):

            times = torch.full((batch_size, ), t, device = self.device)

            time_emb = self.time_embedding(times)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']



            pred_l, pred_x = self.decoder(time_emb, batch.atom_types, x_t, l_t, batch.num_atoms, batch.batch, encoded_xrd)


            pred_x = self.de_translation(pred_x, batch.batch)

            step_size = 1. / infer_timesteps

            x_t_minus_1 = x_t + step_size * pred_x * (1 + step_lr * (1 - t / self.timesteps))

            l_t_minus_1 = l_t - step_size * (pred_l - l_t) / (1. - t / self.timesteps) if not self.keep_lattice else l_t




            traj[t - mult] = {
                'num_atoms' : batch.num_atoms,
                'atom_types' : batch.atom_types,
                'frac_coords' : x_t_minus_1 % 1.,
                'lattices' : l_t_minus_1              
            }

        # traj_stack = {
        #     'num_atoms' : batch.num_atoms,
        #     'atom_types' : batch.atom_types,
        #     'all_frac_coords' : torch.stack([traj[i]['frac_coords'] for i in range(time_start, -1, -mult)]),
        #     'all_lattices' : torch.stack([traj[i]['lattices'] for i in range(time_start, -1, -mult)])
        # }

        tar = traj[0]

        return tar
        # return tar, traj_stack

    # Backward-compatible alias for the typo used in external scripts
    sample_given_inital_cell = sample_given_initial_cell

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        output_dict = self(batch)

        loss_lattice = output_dict['loss_lattice']
        loss_coord = output_dict['loss_coord']
        loss = output_dict['loss']


        self.log_dict(
            {'train_loss': loss,
            'lattice_loss': loss_lattice,
            'coord_loss': loss_coord},
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        if loss.isnan():
            return None

        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        output_dict = self(batch)

        log_dict, loss = self.compute_stats(output_dict, prefix='val')

        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        output_dict = self(batch)

        log_dict, loss = self.compute_stats(output_dict, prefix='test')

        self.log_dict(
            log_dict,
            sync_dist=True,
        )
        return loss

    def compute_stats(self, output_dict, prefix):

        loss_lattice = output_dict['loss_lattice']
        loss_coord = output_dict['loss_coord']
        loss = output_dict['loss']

        log_dict = {
            f'{prefix}_loss': loss,
            f'{prefix}_lattice_loss': loss_lattice,
            f'{prefix}_coord_loss': loss_coord
        }

        return log_dict, loss

    @torch.no_grad()
    def sample_trajectory(self, batch, initial_cell, step_lr = 5, infer_timesteps=200):


        batch_size = batch.num_graphs
        encoded_xrd = self.xrd_encoder(batch.xrd_array)
        encoded_xrd = encoded_xrd/encoded_xrd.norm(dim=-1, keepdim=True)

        x_T = torch.rand([batch.num_nodes, 3]).to(self.device)
        
        l_T = lattice_params_to_matrix_torch(initial_cell[:,:3], initial_cell[:,3:6])

        assert self.timesteps % infer_timesteps == 0

        mult = self.timesteps // infer_timesteps

        time_start = self.timesteps - mult

        traj = {time_start : {
            'num_atoms' : batch.num_atoms,
            'atom_types' : batch.atom_types,
            'frac_coords' : x_T % 1.,
            'lattices' : l_T
        }}


        for t in tqdm(range(time_start, 0, -mult)):

            times = torch.full((batch_size, ), t, device = self.device)

            time_emb = self.time_embedding(times)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']



            pred_l, pred_x = self.decoder(time_emb, batch.atom_types, x_t, l_t, batch.num_atoms, batch.batch, encoded_xrd)


            pred_x = self.de_translation(pred_x, batch.batch)

            step_size = 1. / infer_timesteps

            x_t_minus_1 = x_t + step_size * pred_x * (1 + step_lr * (1 - t / self.timesteps))

            l_t_minus_1 = l_t




            traj[t - mult] = {
                'num_atoms' : batch.num_atoms,
                'atom_types' : batch.atom_types,
                'frac_coords' : x_t_minus_1 % 1.,
                'lattices' : l_t_minus_1              
            }

        traj_stack = {
            'num_atoms' : batch.num_atoms,
            'atom_types' : batch.atom_types,
            'all_frac_coords' : torch.stack([traj[i]['frac_coords'] for i in [995, 700, 400, 0]]),
            'all_lattices' : torch.stack([traj[i]['lattices'] for i in [995, 700, 400, 0]])
        }


        return  traj_stack


class PrefusionBlock(nn.Module):
    """Minimal top-1 retrieval fusion.

    This mirrors OracleCleanFusion but uses the first valid retrieved item
    instead of oracle GT structure embeddings.
    """

    def __init__(self, emb_dim: int = 256):
        super().__init__()
        self.residual = True
        self.ln_ret = nn.LayerNorm(emb_dim)
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 2),
            nn.SiLU(),
            nn.Linear(emb_dim * 2, emb_dim),
        )

    @staticmethod
    def _first_valid_indices(mask: Optional[torch.Tensor], k: int, device: torch.device) -> torch.Tensor:
        if mask is None:
            return torch.zeros((1,), dtype=torch.long, device=device)
        valid = ~mask
        return valid.float().argmax(dim=-1)

    def forward(
        self,
        xrd_emb: torch.Tensor,
        struc_embs: torch.Tensor,
        sims: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            xrd_emb:    (B, D) encoded XRD
            struc_embs: (B, K, D) retrieved structure embeddings
            sims:       (B, K) cosine similarities from FAISS
            mask:       (B, K) bool, True = invalid/padded slot (optional)

        Returns:
            fused: (B, D)
            aux:   dict with diagnostics
        """
        bsz, k, _ = struc_embs.shape
        all_masked = mask.all(dim=-1) if mask is not None else torch.zeros(
            bsz, dtype=torch.bool, device=xrd_emb.device
        )

        if k == 1:
            picked = struc_embs[:, 0, :]
            picked_idx = torch.zeros((bsz,), dtype=torch.long, device=xrd_emb.device)
        else:
            if mask is None:
                picked_idx = torch.zeros((bsz,), dtype=torch.long, device=xrd_emb.device)
            else:
                picked_idx = self._first_valid_indices(mask, k, xrd_emb.device)
            picked = struc_embs[torch.arange(bsz, device=xrd_emb.device), picked_idx]

        picked = picked.masked_fill(all_masked.unsqueeze(-1), 0.0)
        retrieval_delta = self.proj(self.ln_ret(picked))

        fused = xrd_emb + retrieval_delta
        fused_shift = retrieval_delta.norm(dim=-1)
        fused = torch.where(all_masked.unsqueeze(-1), xrd_emb, fused)

        if mask is not None:
            masked_sims = sims.masked_fill(mask, float('-inf'))
            top1_sim = masked_sims.max(dim=-1, keepdim=True).values.masked_fill(all_masked.unsqueeze(-1), 0.0)
        else:
            top1_sim = sims.max(dim=-1, keepdim=True).values

        aux = {
            'top1_sim': top1_sim.squeeze(-1),
            'fused_shift_norm': fused_shift,
        }
        return fused, aux


class OracleCleanFusion(nn.Module):
    """Minimal oracle fusion for clean upper-bound testing.

    This block intentionally removes retrieval-quality gating and uses only
    GT structure embedding injection.
    """

    def __init__(
        self,
        emb_dim: int = 256,
        residual: bool = True,
        learn_alpha: bool = False,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.ln_ret = nn.LayerNorm(emb_dim)
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        if learn_alpha:
            self.alpha = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter('alpha', None)

    @staticmethod
    def _first_valid_indices(mask: Optional[torch.Tensor], k: int, device: torch.device) -> torch.Tensor:
        if mask is None:
            return torch.zeros((1,), dtype=torch.long, device=device)  # caller expands
        valid = ~mask
        return valid.float().argmax(dim=-1)

    def forward(
        self,
        xrd_emb: torch.Tensor,
        struc_embs: torch.Tensor,
        sims: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        bsz, k, dim = struc_embs.shape
        all_masked = mask.all(dim=-1) if mask is not None else torch.zeros(
            bsz, dtype=torch.bool, device=xrd_emb.device
        )

        # Clean oracle should use K=1; if K>1 appears, pick first valid slot.
        if k == 1:
            picked = struc_embs[:, 0, :]
            picked_idx = torch.zeros((bsz,), dtype=torch.long, device=xrd_emb.device)
        else:
            if mask is None:
                picked_idx = torch.zeros((bsz,), dtype=torch.long, device=xrd_emb.device)
            else:
                picked_idx = self._first_valid_indices(mask, k, xrd_emb.device)
            picked = struc_embs[torch.arange(bsz, device=xrd_emb.device), picked_idx]

        picked = picked.masked_fill(all_masked.unsqueeze(-1), 0.0)

        retrieval_delta = self.proj(self.ln_ret(picked))
        scale = F.softplus(self.alpha) if self.alpha is not None else torch.tensor(
            1.0, device=xrd_emb.device
        )
        gate = torch.ones((bsz, 1), device=xrd_emb.device).masked_fill(all_masked.unsqueeze(-1), 0.0)

        if self.residual:
            fused = xrd_emb + scale * retrieval_delta
            fused_shift = (scale * retrieval_delta).norm(dim=-1)
        else:
            fused = scale * retrieval_delta
            fused_shift = fused.norm(dim=-1)
        if self.residual:
            fused = torch.where(all_masked.unsqueeze(-1), xrd_emb, fused)
        else:
            fused = fused.masked_fill(all_masked.unsqueeze(-1), 0.0)

        # Diagnostics kept for logging compatibility.
        if mask is not None:
            masked_sims = sims.masked_fill(mask, float('-inf'))
            top1_sim = masked_sims.max(dim=-1, keepdim=True).values.masked_fill(all_masked.unsqueeze(-1), 0.0)
        else:
            top1_sim = sims.max(dim=-1, keepdim=True).values

        aux = {
            'top1_sim': top1_sim.squeeze(-1),
            'fused_shift_norm': fused_shift,
        }
        return fused, aux


class CSPFlowRAG(CSPFlow):
    """CSPFlow with retrieval-augmented generation via pre-fusion."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        emb_dim = self.hparams.time_dim  # 256
        self._init_retriever()
        self._init_fusion_blocks(emb_dim)
        self._init_oracle_config()

    def _init_retriever(self):
        """Build FAISS retriever from pre-built database."""
        from pxrdgen.retrieval.retriever import XRDRetriever

        self._retriever_cls = XRDRetriever
        self.retriever = XRDRetriever(
            db_path=self.hparams.retrieval_db_path,
            k=self.hparams.retrieval_k,
        )
        self._train_retrieval_cache_enabled = False
        self._train_retrieval_cache_path = self.hparams.get('retrieval_cache_path', None)

        if self._train_retrieval_cache_path:
            cache_path = Path(str(self._train_retrieval_cache_path)).expanduser()
            if not cache_path.is_file():
                raise FileNotFoundError(
                    f"retrieval_cache_path does not exist: {cache_path}"
                )
            self.retriever.load_cache(cache_path)
            self._train_retrieval_cache_enabled = True
            print(f"[RAG CACHE] enabled for train self-exclusion: {cache_path}")

    def _init_fusion_blocks(self, emb_dim: int):
        """Init fusion variants."""
        self.retrieval_fusion = PrefusionBlock(emb_dim=emb_dim)

        self._oracle_clean_fusion = bool(self.hparams.get('oracle_clean_fusion', False))
        self._oracle_clean_force_k1 = bool(self.hparams.get('oracle_clean_force_k1', True))
        self.oracle_clean_fusion = None
        if self._oracle_clean_fusion:
            self.oracle_clean_fusion = OracleCleanFusion(
                emb_dim=emb_dim,
                residual=bool(self.hparams.get('oracle_clean_residual', True)),
                learn_alpha=bool(self.hparams.get('oracle_clean_learn_alpha', False)),
            )

    def _init_oracle_config(self):
        """Init oracle stage switches and per-stage GT retrieval DB paths."""
        self._oracle_repeat_gt = bool(self.hparams.get('oracle_repeat_gt', True))

        retrieval_root = Path(str(self.hparams.retrieval_db_path)).expanduser().parent
        self._oracle_db_paths = {
            'train': str(self.hparams.get('oracle_train_db_path', self.hparams.retrieval_db_path)),
            'valid': str(self.hparams.get('oracle_valid_db_path', retrieval_root / 'valid')),
            'test': str(self.hparams.get('oracle_test_db_path', retrieval_root / 'test')),
        }
        self._oracle_retrievers = {}

        enabled_stages = [
            stage for stage in ('train', 'valid', 'test')
            if self._oracle_enabled_for_stage(stage)
        ]
        if enabled_stages:
            print(f"[ORACLE MODE] enabled stages: {', '.join(enabled_stages)}")
            print(f"[ORACLE MODE] repeat GT to top-k: {self._oracle_repeat_gt}")
            if self._oracle_clean_fusion:
                print("[ORACLE CLEAN] enabled: disable gate-based fusion for oracle stages")
                if self._oracle_clean_force_k1:
                    print("[ORACLE CLEAN] forcing oracle retrieval to k=1")

    def _current_retrieval_stage(self):
        if self.training:
            return 'train'

        # Lightning's `trainer` property raises when the module is detached.
        # Evaluation scripts often load checkpoints directly and call model.eval().
        trainer = self.__dict__.get('_trainer', None)
        if trainer is not None:
            if getattr(trainer, 'sanity_checking', False) or getattr(trainer, 'validating', False):
                return 'valid'
            if getattr(trainer, 'testing', False) or getattr(trainer, 'predicting', False):
                return 'test'

        # Standalone sampling/evaluation scripts default to test-time behavior.
        return 'test'

    def _oracle_enabled_for_stage(self, stage):
        if stage == 'train':
            return bool(self.hparams.get('oracle_train_mode', False))
        if stage == 'valid':
            return bool(self.hparams.get('oracle_valid_mode', False))
        if stage == 'test':
            return bool(self.hparams.get('oracle_test_mode', False))
        raise KeyError(f"Unknown retrieval stage: {stage}")

    def _get_oracle_retriever(self, stage):
        if stage not in self._oracle_db_paths:
            raise KeyError(f"Unknown retrieval stage: {stage}")

        if stage not in self._oracle_retrievers:
            db_path = self._oracle_db_paths[stage]
            retriever_k = self._oracle_retrieval_k()
            self._oracle_retrievers[stage] = self._retriever_cls(
                db_path=db_path,
                k=retriever_k,
            )
            print(f"[ORACLE MODE] GT embeddings for {stage}: {db_path}")
        return self._oracle_retrievers[stage]

    def _encode_retrieval_query(self, xrd_array):
        """Frozen retrieval query encoder in CL-aligned space."""
        with torch.no_grad():
            encoded_xrd = self.xrd_encoder(xrd_array)
            encoded_xrd = F.normalize(encoded_xrd, dim=-1)
        return encoded_xrd

    def _oracle_retrieval_k(self):
        """Top-k used by oracle retrieval path."""
        if self._oracle_clean_fusion and self._oracle_clean_force_k1:
            return 1
        return int(self.hparams.retrieval_k) if self._oracle_repeat_gt else 1

    @staticmethod
    def _retrieval_mask(sims):
        """Padded slots are encoded as very negative similarities."""
        return sims < -1e8

    def _select_fusion_block(self, use_oracle):
        if use_oracle and self._oracle_clean_fusion:
            return self.oracle_clean_fusion
        return self.retrieval_fusion

    def _log_fusion_metrics(self, use_oracle, aux):
        if not self.training or self.__dict__.get('_trainer', None) is None:
            return

        self.log('top1_sim', aux['top1_sim'].mean(), prog_bar=True, sync_dist=True)
        self.log('fused_shift_norm', aux['fused_shift_norm'].mean(), prog_bar=True, sync_dist=True)

    def _retrieve_context(self, batch, exclude=True):
        """Encode XRD and collect retrieval tensors for the current stage."""
        encoded_xrd = self._encode_retrieval_query(batch.xrd_array)

        stage = self._current_retrieval_stage()
        use_oracle = self._oracle_enabled_for_stage(stage)

        if use_oracle:
            assert hasattr(batch, 'mp_id'), "Oracle mode requires batch.mp_id"
            oracle_k = self._oracle_retrieval_k()
            struc_embs, sims, indices = self._get_oracle_retriever(stage).lookup_by_mp_ids(
                batch.mp_id,
                k=oracle_k,
                return_indices=True,
            )
        elif (
            stage == 'train'
            and exclude
            and hasattr(batch, 'mp_id')
            and self._train_retrieval_cache_enabled
        ):
            struc_embs, sims, indices = self.retriever.lookup_cache(
                batch.mp_id,
                return_indices=True,
            )
        elif exclude and hasattr(batch, 'mp_id'):
            # Normal retrieval with self-exclusion (training)
            mp_ids = batch.mp_id
            struc_embs, sims, indices = self.retriever.retrieve_with_exclusion(
                encoded_xrd, mp_ids
            )
        else:
            struc_embs, sims, indices = self.retriever.retrieve(encoded_xrd)

        return {
            'encoded_xrd': encoded_xrd,
            'struc_embs': struc_embs.to(self.device),
            'sims': sims.to(self.device),
            'indices': indices,
            'stage': stage,
            'use_oracle': use_oracle,
        }

    def _encode_and_fuse(self, batch, exclude=True, return_retrieval=False):
        """Encode XRD, retrieve, and fuse into a single conditioning vector."""
        retrieval = self._retrieve_context(batch, exclude=exclude)
        encoded_xrd = retrieval['encoded_xrd']
        struc_embs = retrieval['struc_embs']
        sims = retrieval['sims']

        # Build mask: padded slots have sim = -1e9 from retriever
        mask = self._retrieval_mask(sims)  # (B, K), True = invalid

        fusion_block = self._select_fusion_block(retrieval['use_oracle'])
        fused, aux = fusion_block(encoded_xrd, struc_embs, sims, mask=mask)
        self._log_fusion_metrics(retrieval['use_oracle'], aux)

        if return_retrieval:
            return fused, aux, retrieval
        return fused

    def forward(self, batch):
        batch_size = batch.num_graphs
        times = self.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        c1 = times / self.timesteps
        c0 = 1 - c1

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords

        rand_l, rand_x = torch.randn_like(lattices), torch.rand_like(frac_coords)

        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l
        if self.keep_lattice:
            input_lattice = lattices

        optimal_rand_x = self.lap(rand_x, frac_coords, batch.atom_types, batch.num_atoms, batch.batch)
        optimal_delta_f = self.find_opt_f1_minus_f2(optimal_rand_x, frac_coords)
        optimal_delta_f = self.de_translation(optimal_delta_f, batch.batch)

        c1_per_atom = c1.repeat_interleave(batch.num_atoms)[:, None]
        input_frac_coords = (frac_coords + c1_per_atom * optimal_delta_f) % 1.

        # RAG: encode + retrieve + fuse
        fused_xrd = self._encode_and_fuse(batch, exclude=True)

        pred_l, pred_x = self.decoder(
            time_emb, batch.atom_types, input_frac_coords,
            input_lattice, batch.num_atoms, batch.batch, fused_xrd
        )
        pred_x = self.de_translation(pred_x, batch.batch)
        tar_x = -optimal_delta_f

        loss_lattice = self.clip_loss(F.mse_loss(pred_l, rand_l))
        loss_coord = self.clip_loss(F.mse_loss(pred_x, tar_x))

        loss = (
            self.hparams.cost_lattice * loss_lattice +
            self.hparams.cost_coord * loss_coord
        )

        return {
            'loss': loss,
            'loss_lattice': loss_lattice,
            'loss_coord': loss_coord,
        }

    @torch.no_grad()
    def sample(self, batch, diff_ratio=1.0, step_lr=5, infer_timesteps=200):
        # RAG: encode + retrieve + fuse (no self-exclusion at inference)
        fused_xrd = self._encode_and_fuse(batch, exclude=False)

        batch_size = batch.num_graphs
        l_T = torch.randn([batch_size, 3, 3]).to(self.device)
        if self.keep_lattice:
            l_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        return self._run_sampling_loop(
            batch=batch,
            fused_xrd=fused_xrd,
            initial_lattices=l_T,
            step_lr=step_lr,
            infer_timesteps=infer_timesteps,
            fix_lattice=self.keep_lattice,
        )

    @torch.no_grad()
    def sample_given_initial_cell(self, batch, initial_cell, step_lr=5, infer_timesteps=200):
        fused_xrd = self._encode_and_fuse(batch, exclude=False)
        l_T = lattice_params_to_matrix_torch(initial_cell[:, :3], initial_cell[:, 3:6])

        return self._run_sampling_loop(
            batch=batch,
            fused_xrd=fused_xrd,
            initial_lattices=l_T,
            step_lr=step_lr,
            infer_timesteps=infer_timesteps,
            fix_lattice=True,
        )

    def _run_sampling_loop(self, batch, fused_xrd, initial_lattices, step_lr, infer_timesteps, fix_lattice):
        """Shared sampling loop for random-lattice and fixed-lattice variants."""
        batch_size = batch.num_graphs
        x_T = torch.rand([batch.num_nodes, 3]).to(self.device)

        assert self.timesteps % infer_timesteps == 0
        mult = self.timesteps // infer_timesteps
        time_start = self.timesteps - mult

        traj = {time_start: {
            'num_atoms': batch.num_atoms,
            'atom_types': batch.atom_types,
            'frac_coords': x_T % 1.,
            'lattices': initial_lattices,
        }}

        for t in tqdm(range(time_start, 0, -mult)):
            times = torch.full((batch_size,), t, device=self.device)
            time_emb = self.time_embedding(times)

            x_t = traj[t]['frac_coords']
            l_t = traj[t]['lattices']

            pred_l, pred_x = self.decoder(
                time_emb, batch.atom_types, x_t, l_t,
                batch.num_atoms, batch.batch, fused_xrd
            )
            pred_x = self.de_translation(pred_x, batch.batch)

            step_size = 1. / infer_timesteps
            x_t_minus_1 = x_t + step_size * pred_x * (1 + step_lr * (1 - t / self.timesteps))
            if fix_lattice:
                l_t_minus_1 = l_t
            else:
                l_t_minus_1 = l_t - step_size * (pred_l - l_t) / (1. - t / self.timesteps)

            traj[t - mult] = {
                'num_atoms': batch.num_atoms,
                'atom_types': batch.atom_types,
                'frac_coords': x_t_minus_1 % 1.,
                'lattices': l_t_minus_1,
            }

        return traj[0]

    # Backward-compatible alias
    sample_given_inital_cell = sample_given_initial_cell

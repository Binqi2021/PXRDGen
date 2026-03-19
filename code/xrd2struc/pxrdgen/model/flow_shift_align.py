import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Optional, Tuple, Dict
import hydra
import lightning as L
from torch_scatter import scatter
from tqdm import tqdm
from pxrdgen.model.diff_utils import lattice_params_to_matrix_torch
from collections import OrderedDict
from scipy.optimize import linear_sum_assignment
from pathlib import Path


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
    def sample_given_inital_cell(self, batch, initial_cell, step_lr = 5, infer_timesteps=200):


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
        )
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:

        output_dict = self(batch)

        log_dict, loss = self.compute_stats(output_dict, prefix='test')

        self.log_dict(
            log_dict,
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
    """Cross-attention fusion of XRD query with retrieved structure embeddings.

    Uses single-head attention (K is typically 3-5, multi-head splits would be
    smaller than K and waste capacity). The gate is retrieval-aware: it sees
    xrd_emb, the cross-attention delta, AND retrieval quality statistics
    (top1 sim, mean sim, sim gap) so it can learn to suppress low-quality
    retrievals. Sims are injected as attention bias so the model can leverage
    FAISS similarity scores directly.

    Interface:
        fused, aux = block(xrd_emb, struc_embs, sims, mask=None)
    """

    def __init__(self, emb_dim: int = 256):
        super().__init__()
        # Separate LayerNorms for query and key/value streams
        self.ln_q = nn.LayerNorm(emb_dim)
        self.ln_kv = nn.LayerNorm(emb_dim)
        self.ln_ffn = nn.LayerNorm(emb_dim)

        # Manual single-head attention (to inject sims as logit bias)
        self.q_proj = nn.Linear(emb_dim, emb_dim)
        self.k_proj = nn.Linear(emb_dim, emb_dim)
        self.v_proj = nn.Linear(emb_dim, emb_dim)
        self.scale = emb_dim ** -0.5

        # Learnable scale for sims bias
        self.sim_scale = nn.Parameter(torch.tensor(1.0))

        # FFN to refine the retrieval delta
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * 2),
            nn.SiLU(),
            nn.Linear(emb_dim * 2, emb_dim),
        )

        # Retrieval-aware gate
        # Input: [xrd_emb, retrieval_delta, top1_sim, mean_sim, sim_gap, attn_entropy]
        self.gate_proj = nn.Sequential(
            nn.Linear(emb_dim * 2 + 4, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, 1),
        )

        # Conservative gate init: sigmoid(-1.4) ≈ 0.20
        nn.init.constant_(self.gate_proj[-1].bias, -1.4)
        nn.init.zeros_(self.gate_proj[-1].weight)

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
            aux:   dict with attn_weights, gate, retrieval_stats
        """
        B, K, D = struc_embs.shape

        # Manual attention with sims as logit bias
        query = self.q_proj(self.ln_q(xrd_emb)).unsqueeze(1)  # (B, 1, D)
        kv_normed = self.ln_kv(struc_embs)                     # (B, K, D)
        key = self.k_proj(kv_normed)                            # (B, K, D)
        val = self.v_proj(kv_normed)                            # (B, K, D)

        # Attention logits + learnable sims bias
        logits = (query @ key.transpose(-2, -1)) * self.scale  # (B, 1, K)
        logits = logits + sims.unsqueeze(1) * self.sim_scale   # inject sims

        # Mask invalid/padded slots
        if mask is not None:
            all_masked = mask.all(dim=-1, keepdim=True)           # (B, 1)
            logits = logits.masked_fill(mask.unsqueeze(1), float('-inf'))

        attn_weights = F.softmax(logits, dim=-1)                  # (B, 1, K)

        # Guard against all-masked rows: softmax(-inf,...,-inf) = NaN
        if mask is not None:
            attn_weights = attn_weights.masked_fill(all_masked.unsqueeze(-1), 0.0)

        attn_out = (attn_weights @ val).squeeze(1)                # (B, D)

        # Attention entropy: -sum(w * log(w)), normalized by log(K)
        # High entropy = uniform attention = low retrieval confidence
        aw = attn_weights.squeeze(1)                               # (B, K)
        log_aw = torch.log(aw.clamp(min=1e-8))
        attn_entropy = -(aw * log_aw).sum(dim=-1, keepdim=True)   # (B, 1)
        if K > 1:
            attn_entropy = attn_entropy / math.log(K)              # normalize to [0, 1]

        # Retrieval delta: attention output refined by FFN
        retrieval_delta = attn_out + self.ffn(self.ln_ffn(attn_out))

        # Mask-aware retrieval quality statistics
        if mask is not None:
            valid = ~mask                                          # (B, K)
            valid_count = valid.sum(dim=-1, keepdim=True).clamp(min=1)
            masked_sims = sims.masked_fill(mask, 0.0)
            mean_sim = masked_sims.sum(dim=-1, keepdim=True) / valid_count
            top1_sim = sims[:, 0:1].masked_fill(mask[:, 0:1], 0.0)
            if K > 1:
                sim_gap = (sims[:, 0:1] - sims[:, 1:2]) * valid[:, 1:2].float()
            else:
                sim_gap = torch.zeros_like(top1_sim)
        else:
            top1_sim = sims[:, 0:1]                                # (B, 1)
            mean_sim = sims.mean(dim=-1, keepdim=True)             # (B, 1)
            sim_gap = (top1_sim - sims[:, 1:2]) if K > 1 else torch.zeros_like(top1_sim)

        # Retrieval-aware gate (includes attn_entropy)
        gate_input = torch.cat([
            xrd_emb, retrieval_delta, top1_sim, mean_sim, sim_gap, attn_entropy,
        ], dim=-1)
        gate = torch.sigmoid(self.gate_proj(gate_input))           # (B, 1)

        # All-masked samples: force gate to 0 (pure xrd_emb passthrough)
        if mask is not None:
            gate = gate.masked_fill(all_masked, 0.0)

        # fused = xrd_emb + gate * retrieval_delta
        fused = xrd_emb + gate * retrieval_delta

        aux = {
            'attn_weights': aw,                            # (B, K)
            'gate': gate.squeeze(-1),                      # (B,)
            'top1_sim': top1_sim.squeeze(-1),              # (B,)
            'mean_sim': mean_sim.squeeze(-1),              # (B,)
            'sim_gap': sim_gap.squeeze(-1),                # (B,)
            'attn_entropy': attn_entropy.squeeze(-1),      # (B,)
        }
        return fused, aux


class CSPFlowRAG(CSPFlow):
    """CSPFlow with retrieval-augmented generation via pre-fusion."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # Retriever (loaded from pre-built FAISS database)
        from pxrdgen.retrieval.retriever import XRDRetriever
        self.retriever = XRDRetriever(
            db_path=self.hparams.retrieval_db_path,
            k=self.hparams.retrieval_k,
        )

        # Pre-fusion: cross-attention over retrieved structure embeddings
        emb_dim = self.hparams.time_dim  # 256
        self.retrieval_fusion = PrefusionBlock(emb_dim=emb_dim)

        # Oracle mode: load a separate retriever for GT embedding lookup
        self._oracle_mode = self.hparams.get('oracle_mode', False)
        if self._oracle_mode:
            oracle_db = self.hparams.get('oracle_db_path', self.hparams.retrieval_db_path)
            self._oracle_retriever = XRDRetriever(db_path=oracle_db, k=1)
            print(f"[ORACLE MODE] GT embeddings from: {oracle_db}")

        # Precomputed retrieval cache (skip FAISS during training)
        cache_path = self.hparams.get('retrieval_cache_path', None)
        if cache_path and Path(cache_path).exists():
            self.retriever.load_cache(cache_path)

    def _encode_and_fuse(self, batch, exclude=True):
        """Encode XRD, retrieve, and fuse into a single conditioning vector."""
        # Frozen encoder: block gradient to preserve CL alignment with FAISS index
        with torch.no_grad():
            encoded_xrd = self.xrd_encoder(batch.xrd_array)
            encoded_xrd = F.normalize(encoded_xrd, dim=-1)

        # Oracle mode: use GT structure embedding instead of FAISS retrieval
        if self._oracle_mode and not self.training:
            assert hasattr(batch, 'mp_id'), "Oracle mode requires batch.mp_id"
            struc_embs, sims = self._oracle_retriever.lookup_by_mp_ids(batch.mp_id)
        elif self.retriever._cache is not None and hasattr(batch, 'mp_id'):
            # Precomputed cache: skip FAISS entirely
            struc_embs, sims = self.retriever.lookup_cache(batch.mp_id)
        elif exclude and hasattr(batch, 'mp_id'):
            # Normal retrieval with self-exclusion (training)
            mp_ids = batch.mp_id
            struc_embs, sims, _ = self.retriever.retrieve_with_exclusion(
                encoded_xrd, mp_ids
            )
        else:
            struc_embs, sims, _ = self.retriever.retrieve(encoded_xrd)

        # Move retrieved tensors to model device
        struc_embs = struc_embs.to(self.device)
        sims = sims.to(self.device)

        # Cross-attention fusion: xrd attends directly to K retrieved embeddings
        fused, aux = self.retrieval_fusion(encoded_xrd, struc_embs, sims)
        if self.training:
            self.log('top1_sim', aux['top1_sim'].mean(), prog_bar=True)
            self.log('fusion_gate', aux['gate'].mean(), prog_bar=True)
            self.log('mean_sim', aux['mean_sim'].mean())
            self.log('sim_gap', aux['sim_gap'].mean())
            self.log('attn_entropy', aux['attn_entropy'].mean())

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
        batch_size = batch.num_graphs

        # RAG: encode + retrieve + fuse (no self-exclusion at inference)
        fused_xrd = self._encode_and_fuse(batch, exclude=False)

        l_T = torch.randn([batch_size, 3, 3]).to(self.device)
        x_T = torch.rand([batch.num_nodes, 3]).to(self.device)
        if self.keep_lattice:
            l_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        assert self.timesteps % infer_timesteps == 0
        mult = self.timesteps // infer_timesteps
        time_start = self.timesteps - mult

        traj = {time_start: {
            'num_atoms': batch.num_atoms,
            'atom_types': batch.atom_types,
            'frac_coords': x_T % 1.,
            'lattices': l_T,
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
            l_t_minus_1 = l_t - step_size * (pred_l - l_t) / (1. - t / self.timesteps) if not self.keep_lattice else l_t

            traj[t - mult] = {
                'num_atoms': batch.num_atoms,
                'atom_types': batch.atom_types,
                'frac_coords': x_t_minus_1 % 1.,
                'lattices': l_t_minus_1,
            }

        return traj[0]

    @torch.no_grad()
    def sample_given_inital_cell(self, batch, initial_cell, step_lr=5, infer_timesteps=200):
        batch_size = batch.num_graphs
        fused_xrd = self._encode_and_fuse(batch, exclude=False)

        x_T = torch.rand([batch.num_nodes, 3]).to(self.device)
        l_T = lattice_params_to_matrix_torch(initial_cell[:, :3], initial_cell[:, 3:6])

        assert self.timesteps % infer_timesteps == 0
        mult = self.timesteps // infer_timesteps
        time_start = self.timesteps - mult

        traj = {time_start: {
            'num_atoms': batch.num_atoms,
            'atom_types': batch.atom_types,
            'frac_coords': x_T % 1.,
            'lattices': l_T,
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
            l_t_minus_1 = l_t

            traj[t - mult] = {
                'num_atoms': batch.num_atoms,
                'atom_types': batch.atom_types,
                'frac_coords': x_t_minus_1 % 1.,
                'lattices': l_t_minus_1,
            }

        return traj[0]
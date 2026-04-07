from pathlib import Path
import argparse
import hydra
from omegaconf import OmegaConf
import warnings
import torch
import sys
import os
sys.path.append('.')
from checkpoint_utils import add_checkpoint_args, checkpoint_output_prefix, get_checkpoint_selector, resolve_checkpoint
from pxrdgen.model.flow_shift_align import CSPFlow, CSPFlowRAG
from torch_geometric.data import Batch
import time
warnings.filterwarnings('ignore')


def load_model(model_path, load_data=False, ckpt_selector='best', oracle=False, oracle_clean=False):
    cfg = OmegaConf.load(model_path / '.hydra' / 'config.yaml')
    workpath = os.environ.get('PXRDGEN_WORKPATH', str(model_path))
    OmegaConf.update(cfg, 'workpath', workpath, merge=True)

    ckpt_path = resolve_checkpoint(model_path, ckpt_selector)
    print(str(ckpt_path))

    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)

    if oracle:
        model_cfg['oracle_train_mode'] = False
        model_cfg['oracle_valid_mode'] = False
        model_cfg['oracle_test_mode'] = True
        model_cfg['oracle_test_db_path'] = str(Path(workpath) / 'retrieval_db' / 'test')
        print('[ORACLE MODE] Enabled - using GT structure embeddings for evaluation')
        if oracle_clean:
            model_cfg['oracle_clean_fusion'] = True
            model_cfg['oracle_clean_force_k1'] = True
            model_cfg['oracle_repeat_gt'] = False
            model_cfg['retrieval_k'] = 1
            print('[ORACLE CLEAN] Enabled - k=1 and gate-free minimal fusion for upper-bound testing')

    target = model_cfg.get('_target_', '')
    if 'CSPFlowRAG' in target:
        model = CSPFlowRAG.load_from_checkpoint(str(ckpt_path), **model_cfg)
    else:
        model = CSPFlow.load_from_checkpoint(str(ckpt_path), **model_cfg)
    model.eval()

    if load_data:
        datamodule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)
        datamodule.setup()
        testloader = datamodule.test_dataloader()
        return model, testloader, ckpt_path

    return model, ckpt_path


def lattices_to_params_shape(lattices):
    lengths = torch.sqrt(torch.sum(lattices ** 2, dim=-1))
    angles = torch.zeros_like(lengths)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        angles[..., i] = torch.clamp(
            torch.sum(lattices[..., j, :] * lattices[..., k, :], dim=-1) /
            (lengths[..., j] * lengths[..., k]),
            -1.,
            1.,
        )
    angles = torch.arccos(angles) * 180.0 / torch.pi

    return lengths, angles


def flow(loader, model, num_evals, step_lr=5, infer_timesteps=200):
    frac_coords = []
    num_atoms = []
    atom_types = []
    lattices = []
    input_data_list = []
    for idx, batch in enumerate(iter(loader)):
        batch.to(model.device)
        batch_frac_coords, batch_num_atoms, batch_atom_types = [], [], []
        batch_lattices = []
        for eval_idx in range(num_evals):
            print(f'batch {idx} / {len(loader)}, sample {eval_idx} / {num_evals}')
            outputs = model.sample(batch, step_lr=step_lr, infer_timesteps=infer_timesteps)
            batch_frac_coords.append(outputs['frac_coords'].detach().cpu())
            batch_num_atoms.append(outputs['num_atoms'].detach().cpu())
            batch_atom_types.append(outputs['atom_types'].detach().cpu())
            batch_lattices.append(outputs['lattices'].detach().cpu())

        frac_coords.append(torch.stack(batch_frac_coords, dim=0))
        num_atoms.append(torch.stack(batch_num_atoms, dim=0))
        atom_types.append(torch.stack(batch_atom_types, dim=0))
        lattices.append(torch.stack(batch_lattices, dim=0))
        input_data_list = input_data_list + batch.to_data_list()

    frac_coords = torch.cat(frac_coords, dim=1)
    num_atoms = torch.cat(num_atoms, dim=1)
    atom_types = torch.cat(atom_types, dim=1)
    lattices = torch.cat(lattices, dim=1)
    lengths, angles = lattices_to_params_shape(lattices)
    input_data_batch = Batch.from_data_list(input_data_list)

    return frac_coords, atom_types, lattices, lengths, angles, num_atoms, input_data_batch


def main(args):
    if args.oracle_clean and not args.oracle:
        raise ValueError("--oracle_clean requires --oracle")

    startime = time.time()
    num_eval = args.num_evals
    model_path = Path(args.model_path)
    ckpt_selector = get_checkpoint_selector(args, default='best')

    diff_model, test_loader, ckpt_path = load_model(
        model_path,
        load_data=True,
        ckpt_selector=ckpt_selector,
        oracle=args.oracle,
        oracle_clean=args.oracle_clean,
    )
    frac_coords, atom_types, lattices, lengths, angles, num_atoms, input_data_batch = flow(
        test_loader,
        diff_model,
        num_eval,
    )

    if args.oracle and args.oracle_clean:
        oracle_tag = '_oracle_clean'
    elif args.oracle:
        oracle_tag = '_oracle'
    else:
        oracle_tag = ''
    save_prefix = checkpoint_output_prefix(ckpt_selector, ckpt_path)
    save_name = f'{save_prefix}_sample{num_eval}{oracle_tag}_{args.order}.pt'

    torch.save({
        'input_data_batch': input_data_batch,
        'frac_coords': frac_coords,
        'num_atoms': num_atoms,
        'atom_types': atom_types,
        'lattices': lattices,
        'lengths': lengths,
        'angles': angles,
        'checkpoint_path': str(ckpt_path),
        'checkpoint_selector': ckpt_selector,
        'checkpoint_prefix': save_prefix,
    }, model_path / save_name)
    endtime = time.time()
    print('use time %s s.' % (endtime - startime))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--num_evals', default=1, type=int)
    add_checkpoint_args(parser, default='best')
    parser.add_argument('--order', default=0, type=int)
    parser.add_argument('--oracle', action='store_true', help='GT-embedding oracle mode (upper-bound test)')
    parser.add_argument('--oracle_clean', action='store_true', help='Use clean oracle fusion (k=1, no retrieval gate)')
    args = parser.parse_args()
    main(args)

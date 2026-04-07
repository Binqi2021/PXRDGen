from pathlib import Path
import re

import torch


def add_checkpoint_args(parser, default='best'):
    parser.add_argument(
        '--ckpt',
        default=default,
        help=(
            'Checkpoint selector. Supports: best, last, last_one, latest, '
            'integer index in sorted *.ckpt, exact file name, or checkpoint path.'
        ),
    )
    parser.add_argument(
        '--label',
        dest='label_alias',
        default=None,
        help='Deprecated alias for --ckpt. Supports the same values.',
    )


def get_checkpoint_selector(args, default='best'):
    ckpt = getattr(args, 'ckpt', None)
    label_alias = getattr(args, 'label_alias', None)

    if ckpt not in (None, '') and label_alias not in (None, '') and str(ckpt) != str(label_alias):
        raise ValueError(f'Conflicting checkpoint selectors: --ckpt={ckpt} vs --label={label_alias}')

    selector = ckpt if ckpt not in (None, '') else label_alias
    if selector in (None, ''):
        selector = default
    if selector in (None, ''):
        raise ValueError('No checkpoint selector provided.')
    return str(selector)


def list_checkpoints(model_path):
    ckpts = sorted(Path(model_path).glob('*.ckpt'))
    if not ckpts:
        raise FileNotFoundError(f'No checkpoint found under {model_path}')
    return ckpts


def resolve_checkpoint(model_path, selector='best'):
    model_path = Path(model_path)
    ckpts = list_checkpoints(model_path)
    selector_text = str(selector).strip()

    index = _parse_index(selector_text)
    if index is not None:
        if index < -len(ckpts) or index >= len(ckpts):
            raise IndexError(f'checkpoint index {index} out of range [-{len(ckpts)}, {len(ckpts) - 1}] for {model_path}')
        return _normalize_path(ckpts[index])

    lowered = selector_text.lower()
    if lowered == 'best':
        return _resolve_best_checkpoint(model_path, ckpts)
    if lowered == 'latest':
        lowered = 'last_one'
    if lowered in {'last', 'last_one'}:
        return _resolve_named_checkpoint(model_path, f'{lowered}.ckpt')

    return _resolve_explicit_checkpoint(model_path, selector_text, ckpts)


def checkpoint_output_prefix(selector, ckpt_path):
    selector_text = str(selector).strip()
    lowered = selector_text.lower()
    if lowered == 'latest':
        lowered = 'last_one'

    if lowered in {'best', 'last', 'last_one'}:
        return lowered

    index = _parse_index(selector_text)
    stem = sanitize_checkpoint_tag(Path(ckpt_path).stem)
    if index is not None:
        return f'ckpt_idx{index}_{stem}'
    return f'ckpt_{stem}'


def sanitize_checkpoint_tag(text):
    return re.sub(r'[^A-Za-z0-9._=-]+', '_', str(text)).strip('_')


def _resolve_named_checkpoint(model_path, filename):
    path = model_path / filename
    if not path.exists():
        raise FileNotFoundError(f'{filename} not found under {model_path}')
    return _normalize_path(path)


def _resolve_explicit_checkpoint(model_path, selector_text, ckpts):
    candidate = Path(selector_text)
    candidates = []

    if candidate.is_absolute():
        candidates.append(candidate)
    else:
        candidates.append(model_path / candidate)

    if candidate.suffix != '.ckpt':
        candidates.append(model_path / f'{selector_text}.ckpt')

    for path in candidates:
        if path.exists():
            return _normalize_path(path)

    for ckpt_path in ckpts:
        if ckpt_path.name == selector_text or ckpt_path.stem == selector_text:
            return _normalize_path(ckpt_path)

    raise FileNotFoundError(f'Could not resolve checkpoint selector "{selector_text}" under {model_path}')


def _resolve_best_checkpoint(model_path, ckpts):
    best_path = model_path / 'best.ckpt'
    if best_path.exists():
        return _normalize_path(best_path)

    if len(ckpts) == 1:
        return _normalize_path(ckpts[0])

    metadata_sources = []
    for name in ('last_one.ckpt', 'last.ckpt'):
        path = model_path / name
        if path.exists():
            metadata_sources.append(path)
    for ckpt_path in reversed(ckpts):
        if ckpt_path not in metadata_sources:
            metadata_sources.append(ckpt_path)

    for source_path in metadata_sources:
        best_model_path = _extract_best_model_path(source_path, model_path, ckpts)
        if best_model_path is not None:
            return best_model_path

    raise ValueError(
        f'Could not determine best checkpoint under {model_path}. '
        'Try --ckpt last_one or pass an explicit checkpoint file.'
    )


def _extract_best_model_path(source_path, model_path, ckpts):
    ckpt_obj = _load_checkpoint_cpu(source_path)
    callbacks = ckpt_obj.get('callbacks', {})
    fallback_path = None

    for callback_state in callbacks.values():
        if not isinstance(callback_state, dict):
            continue
        best_model_path = callback_state.get('best_model_path')
        if not best_model_path:
            continue

        resolved_path = _match_checkpoint_path(best_model_path, model_path, ckpts)
        if resolved_path is None:
            continue

        if callback_state.get('best_model_score') is not None:
            return resolved_path
        if fallback_path is None:
            fallback_path = resolved_path

    return fallback_path


def _match_checkpoint_path(best_model_path, model_path, ckpts):
    candidate = Path(best_model_path)
    if candidate.exists():
        return _normalize_path(candidate)

    local_candidate = model_path / candidate.name
    if local_candidate.exists():
        return _normalize_path(local_candidate)

    for ckpt_path in ckpts:
        if ckpt_path.name == candidate.name:
            return _normalize_path(ckpt_path)

    return None


def _load_checkpoint_cpu(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def _normalize_path(path):
    return Path(path).expanduser().resolve()


def _parse_index(text):
    if text.lstrip('-').isdigit():
        return int(text)
    return None

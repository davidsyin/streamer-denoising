"""Run the trained CC model on physical charge density on a uniform (z, r) grid."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import argparse
from pathlib import Path
import numpy as np
import torch
from model import ChargeConserving

HERE = Path(__file__).resolve().parent


def load_model(checkpoint=HERE / 'best.pt', device='cuda:0'):
    """Load a trusted local checkpoint; return model and configuration."""
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = ckpt['config']
    model = ChargeConserving(
        filters=config['filters'], l=config['l'], m=config['m'],
        checkpoint_partition=False,
    ).to(device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()
    return model, config


@torch.inference_mode()
def predict_charge(model, density):
    """Physical [z,r] rho -> float32 [z,r] rho, both in C/m^3.

    The radial dimension starts at the axis with uniformly spaced cell centers.
    Radial weighting is applied inside the model; do not weight inputs yourself.
    """
    density = np.asarray(density)
    if density.ndim != 2:
        raise ValueError('Expected charge density with shape [z,r]')
    if not np.isfinite(density).all():
        raise ValueError('Nonfinite input')
    device = next(model.parameters()).device
    x = torch.from_numpy(np.array(density[None, None], dtype=np.float32, copy=True)).to(device)
    # Preserve float32 conservation accuracy, including when a caller enables AMP.
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device.type, enabled=False):
            result = model(x)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    if result.shape != x.shape or not bool(torch.isfinite(result).all()):
        raise RuntimeError('Invalid prediction shape or nonfinite prediction')
    return result[0, 0].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=HERE / 'best.pt')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--index', type=int, help='Sample index for a dataset [N,z,r] or [N,z,r,3]')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    data = np.load(args.input, mmap_mode='r', allow_pickle=False)
    if args.index is not None:
        if data.ndim not in (3, 4):
            parser.error('--index requires a dataset [N,z,r] or [N,z,r,3]')
        data = data[args.index]
    elif data.ndim == 4 or (data.ndim == 3 and data.shape[-1] != 3):
        parser.error('--index is required for a dataset containing multiple samples')
    if data.ndim == 3 and data.shape[-1] == 3:
        data = data[..., 0]
    if data.ndim != 2:
        parser.error('Expected a charge grid [z,r] or fields [z,r,3] after sample selection')
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    model, _ = load_model(args.checkpoint, args.device)
    prediction = predict_charge(model, data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as f:
        np.save(f, prediction)
    print(f'Saved {args.output}: shape={prediction.shape}, dtype={prediction.dtype}, units=C/m^3', flush=True)


if __name__ == '__main__':
    main()

"""Load the trained charge-only Restormer and predict physical charge density."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
from pathlib import Path
import numpy as np
import torch
from model import build_model

HERE=Path(__file__).resolve().parent


def load_model(checkpoint=HERE/'best.pt',device='cuda:0'):
    """Load a trusted local training checkpoint; returns model, normalization, config."""
    device=torch.device(device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4)
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    config,norm=ckpt['config'],ckpt['normalization']
    if config.get('data_version')!='charge_only_v2' or norm.get('data_version')!='charge_only_v2':
        raise ValueError('Expected a charge-only checkpoint, with its matching normalization')
    model=build_model(config,activation_checkpoint=False).to(device)
    model.load_state_dict(ckpt['model'],strict=True);model.eval()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    return model,norm,config


@torch.inference_mode()
def predict_charge(model,normalization,fields):
    """[z,r,3] physical rho/vr/vz -> [z,r] float32 charge density in C/m^3.

    Supply noisy rho in C/m^3 and exact electron velocities in m/s. No external
    normalization is needed. The complete grid is passed through the model.
    """
    fields=np.asarray(fields)
    if fields.ndim!=3 or fields.shape[-1]!=3 or any(n%8 for n in fields.shape[:2]):
        raise ValueError('Expected [z,r,3], with both spatial dimensions divisible by 8')
    if not np.isfinite(fields).all():raise ValueError('Nonfinite input')
    device=next(model.parameters()).device
    x=torch.from_numpy(np.array(fields.transpose(2,0,1)[None],dtype=np.float32,copy=True)).to(device)
    mean=torch.tensor(normalization['mean'],device=device)[None,:,None,None]
    std=torch.tensor(normalization['std'],device=device)[None,:,None,None]
    if not bool((std>0).all()):raise ValueError('Invalid checkpoint normalization')
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        result=model((x-mean)/std)
    if result.shape!=(1,1,*fields.shape[:2]):raise RuntimeError(f'Unexpected output shape: {result.shape}')
    physical=result[0,0].float()*std[0,0,0,0]+mean[0,0,0,0]
    if not bool(torch.isfinite(physical).all()):raise RuntimeError('Nonfinite prediction')
    return physical.cpu().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=HERE/'best.pt')
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--index',type=int,help='Required for input [sample,z,r,3]; omitted for [z,r,3]')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    data=np.load(args.input,mmap_mode='r',allow_pickle=False)
    if data.ndim==4:
        if args.index is None:parser.error('--index is required for a dataset containing multiple samples')
        data=data[args.index]
    elif args.index is not None:parser.error('--index is only used for 4D datasets')
    if args.output.exists():raise FileExistsError(f'Refusing to overwrite {args.output}')
    model,norm,_=load_model(args.checkpoint,args.device)
    prediction=predict_charge(model,norm,data)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('wb') as f:np.save(f,prediction)
    print(f'Saved {args.output}: shape={prediction.shape}, dtype={prediction.dtype}, units=C/m^3',flush=True)


if __name__=='__main__':main()

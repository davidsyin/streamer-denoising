import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import json
import math
import signal
import time
from pathlib import Path
import numpy as np
import torch
from model import build_model
from losses import loss_components
from prepare_data import atomic_json

HERE = Path(__file__).resolve().parent


def load_pair(manifest,index):
    x=np.load(manifest['input'],mmap_mode='r')
    y=np.load(manifest['label_path'],mmap_mode='r')
    a=np.array(x[index].transpose(2,0,1),dtype=np.float32,copy=True)
    b=np.array(y[index].transpose(2,0,1),dtype=np.float32,copy=True)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite input/label')
    if not np.array_equal(a[1:],b[1:]):raise ValueError('Velocity inputs must equal clean velocities exactly')
    return torch.from_numpy(a[None]).cuda(),torch.from_numpy(b[None]).cuda()


def run():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--dim',type=int);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    config=json.loads((HERE/'config.json').read_text())
    if args.dim:config['architecture']['dim']=args.dim
    torch.set_num_threads(4);torch.manual_seed(config['seed'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 GPU required by this configuration')
    manifest=json.loads((HERE/'manifest.json').read_text())
    progress=json.loads((HERE/'generation-progress.json').read_text())
    if progress['state']!='complete':raise RuntimeError('Data generation must finish first')
    norm=json.loads((HERE/'normalization.json').read_text())
    if any(v.get('data_version')!=config['data_version'] for v in (manifest,progress,norm)):
        raise RuntimeError('Data/normalization version does not match this charge-only model')
    model=build_model(config).cuda()
    torch.nn.init.zeros_(model.output.weight)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    mean=torch.tensor(norm['mean'],device='cuda')[None,:,None,None]
    std=torch.tensor(norm['std'],device='cuda')[None,:,None,None]
    status=dict(pid=os.getpid(),gpu=torch.cuda.get_device_name(0),shape=config['full_grid_shape'],
                parameters=sum(p.numel() for p in model.parameters()),batch_size=1,
                started_unix=time.time(),architecture=config['architecture'])
    status_path=HERE/('smoke-status.json' if args.smoke else 'status.json')
    def update(state,**kw):
        status.update(state=state,updated_unix=time.time(),**kw);atomic_json(status_path,status)
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    history=[];best=math.inf;global_step=0;first_epoch=1
    def save(name,epoch):
        path=HERE/name;tmp=path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                        global_step=global_step,history=history,best=best,config=config,normalization=norm,
                        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
        tmp.replace(path)
    if args.resume:
        ckpt=torch.load(HERE/'last.pt',map_location='cpu',weights_only=False)
        if ckpt['config']['architecture']!=config['architecture']:raise ValueError('Resume architecture mismatch')
        model.load_state_dict(ckpt['model']);optimizer.load_state_dict(ckpt['optimizer'])
        history=ckpt['history'];best=ckpt['best'];global_step=ckpt['global_step'];first_epoch=ckpt['epoch']+1
        torch.set_rng_state(ckpt['torch_rng']);torch.cuda.set_rng_state(ckpt['cuda_rng'])
    try:
        update('starting')
        if args.smoke:
            start=time.monotonic();x,y=load_pair(manifest,0)
            model.train();optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model((x-mean)/std)
            loss,values=loss_components(pred,y,norm,config);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
            # Validation only: do not update parameters or start training.
            torch.cuda.synchronize()
            report={k:float(v.detach()) for k,v in values.items()}
            update('passed',optimizer_updates=0,output_shape=list(pred.shape),metrics=report,gradient_norm=float(grad),seconds=time.monotonic()-start,
                   peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30)
            atomic_json(HERE/f"smoke-dim-{config['architecture']['dim']}.json",status)
            print(json.dumps(status),flush=True);return
        split=json.loads((HERE/'split-indices.json').read_text())
        atomic_json(HERE/'effective-config.json',dict(**config,normalization=norm,split_counts={k:len(v) for k,v in split.items()}))
        for epoch in range(first_epoch,config['epochs']+1):
            start=time.monotonic();record=dict(epoch=epoch)
            for phase in ('train','val'):
                model.train(phase=='train');sums={}
                indices=list(split[phase])
                if phase=='train':
                    rng=np.random.default_rng(config['seed']+epoch);rng.shuffle(indices)
                for step,index in enumerate(indices,1):
                    update('training',epoch=epoch,phase=phase,step=step,steps=len(indices),sample=index)
                    x,y=load_pair(manifest,index)
                    optimizer.zero_grad(set_to_none=True)
                    if phase=='train':
                        global_step+=1
                        frac=(epoch-1)/max(1,config['epochs']-1)
                        lr=config['minimum_learning_rate']+.5*(config['learning_rate']-config['minimum_learning_rate'])*(1+math.cos(math.pi*frac))
                        lr*=min(1,global_step/config['warmup_steps'])
                        for group in optimizer.param_groups:group['lr']=lr
                    with torch.set_grad_enabled(phase=='train'):
                        with torch.autocast('cuda',dtype=torch.bfloat16):pred=model((x-mean)/std)
                        loss,values=loss_components(pred,y,norm,config)
                        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                        if phase=='train':
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
                            optimizer.step()
                    metrics={k:float(v.detach()) for k,v in values.items()}
                    for k,v in metrics.items():sums[k]=sums.get(k,0)+v
                    update('training',latest=metrics,global_step=global_step,learning_rate=optimizer.param_groups[0]['lr'],
                           peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30)
                    print(json.dumps(dict(epoch=epoch,phase=phase,step=step,sample=index,**metrics)),flush=True)
                    del x,y,pred,loss,values
                    if phase=='train' and global_step%10==0:save('latest-step.pt',epoch)
                    if stopping:
                        save('interrupted.pt',epoch);update('stopped');return
                record[phase]={k:v/len(indices) for k,v in sums.items()}
            record['seconds']=time.monotonic()-start;history.append(record)
            atomic_json(HERE/'history.json',history)
            if record['val']['loss']<best:
                best=record['val']['loss'];save('best.pt',epoch)
            save('last.pt',epoch);update('training',best_val_loss=best)
            print(json.dumps(record),flush=True)
        model.load_state_dict(torch.load(HERE/'best.pt',map_location='cpu',weights_only=False)['model'])
        model.eval();sums={}
        with torch.no_grad():
            for index in split['test']:
                x,y=load_pair(manifest,index)
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model((x-mean)/std)
                _,values=loss_components(pred,y,norm,config)
                for k,v in values.items():sums[k]=sums.get(k,0)+float(v)
        atomic_json(HERE/'test-metrics.json',{k:v/len(split['test']) for k,v in sums.items()});update('complete')
    except BaseException as exc:
        update('failed',error=repr(exc),peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30)
        raise


if __name__=='__main__':run()

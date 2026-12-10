"""Train the CC denoiser on complete cylindrical grids; no resampling or crops."""
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json
import signal
import time
import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from model import ChargeConserving

HERE=Path(__file__).resolve().parent


def write_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


class FullPairs(Dataset):
    def __init__(self,config,indices):
        self.x=np.load(config['input'],mmap_mode='r')
        self.delta=np.load(config['label'],mmap_mode='r')
        if self.x.shape!=self.delta.shape or self.x.shape[1:]!=(10240,1536):
            raise ValueError('Expected aligned full 10240x1536 grids')
        self.indices=indices
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        row=self.indices[i]
        x=np.array(self.x[row],dtype=np.float32,copy=True)
        delta=np.array(self.delta[row],dtype=np.float32,copy=True)
        if not np.isfinite(x).all() or not np.isfinite(delta).all():raise ValueError('Nonfinite source')
        return torch.from_numpy(x[None]),torch.from_numpy(delta[None])


def metrics_loss(model,x,delta,config):
    predicted=model(x)
    # Retain current correction labels: predicted correction = denoised - noisy.
    error=(predicted-x)-delta
    clean=x+delta
    mse=error.square().mean()
    weighted=(error.square()*(1+(clean/config['weight_factor']).square())).mean()
    reg=model.regularization()
    loss=weighted+config['alpha']*reg
    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
    with torch.no_grad():
        radial=torch.arange(x.shape[-1],device=x.device,dtype=torch.float64)+.5
        charge_error=((predicted.double()-x.double())*radial).sum(dim=(-3,-2,-1))
        l1=(x.double().abs()*radial).sum(dim=(-3,-2,-1)).clamp_min(1e-30)
        rel=(charge_error.abs()/l1).max().item()
        factor=2*math.pi*(config['radius_m']/x.shape[-1])**2*(config['length_m']/x.shape[-2])
        values=dict(mse=mse.item(),normalized_correction_mse=mse.item()/config['correction_std']**2,
                    weighted_mse=weighted.item(),regularization=reg.item(),loss=loss.item(),
                    conservation_error_over_input_l1=rel,
                    abs_charge_change_coulomb=charge_error.abs().max().item()*factor)
        if rel>config['conservation_tolerance']:
            raise ValueError(f'Charge conservation check failed: {rel}')
    return loss,values


def main():
    config=json.loads((HERE/'config.json').read_text())
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);torch.manual_seed(config['seed'])
    # Conservation checks need full float32 convolution precision, not TF32.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    split=json.loads(Path(config['split']).read_text())
    sets={k:FullPairs(config,split[k]) for k in ('train','val','test')}
    loaders={k:DataLoader(v,batch_size=config['batch_size'],shuffle=k=='train',num_workers=0,pin_memory=True)
             for k,v in sets.items()}
    model=ChargeConserving().cuda().to(memory_format=torch.channels_last)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],eps=1e-7)
    status=dict(pid=os.getpid(),gpu=torch.cuda.get_device_name(0),shape=[10240,1536],
                batch_size=config['batch_size'],parameters=sum(p.numel() for p in model.parameters()),
                epochs=config['epochs'],started_unix=time.time())
    def update(state,**kwargs):
        status.update(state=state,updated_unix=time.time(),**kwargs);write_json(HERE/'status.json',status)
    def save(path,epoch,history):
        tmp=path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                        history=history,config=config,torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()),tmp);tmp.replace(path)
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    history=[];best=math.inf
    try:
        update('training')
        for epoch in range(1,config['epochs']+1):
            start=time.monotonic();record=dict(epoch=epoch)
            for phase in ('train','val'):
                model.train(phase=='train');sums={};count=0;maximum=0.
                for step,(x,delta) in enumerate(loaders[phase],1):
                    x=x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
                    delta=delta.cuda(non_blocking=True)
                    with torch.set_grad_enabled(phase=='train'):
                        optimizer.zero_grad(set_to_none=True)
                        loss,values=metrics_loss(model,x,delta,config)
                        if phase=='train':
                            loss.backward()
                            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                                raise ValueError('Nonfinite gradients')
                            torch.nn.utils.clip_grad_value_(model.parameters(),config['clipvalue'])
                            optimizer.step()
                    for key,value in values.items():sums[key]=sums.get(key,0)+value*len(x)
                    count+=len(x);maximum=max(maximum,values['conservation_error_over_input_l1'])
                    update('training',epoch=epoch,phase=phase,step=step,steps=len(loaders[phase]),
                           latest=values,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/2**30)
                    print(json.dumps(dict(epoch=epoch,phase=phase,step=step,**values)),flush=True)
                    if stopping:
                        save(HERE/'interrupted.pt',epoch,history);update('stopped');return
                record[phase]={k:v/count for k,v in sums.items()}
                record[phase]['max_conservation_error_over_input_l1']=maximum
            record['seconds']=time.monotonic()-start
            history.append(record);write_json(HERE/'history.json',history)
            save(HERE/'last.pt',epoch,history)
            if record['val']['loss']<best:
                best=record['val']['loss'];save(HERE/'best.pt',epoch,history)
            update('training',best_val_loss=best)
            print(json.dumps(record),flush=True)
        model.load_state_dict(torch.load(HERE/'best.pt',map_location='cpu',weights_only=False)['model'])
        model.eval();values_all=[]
        with torch.no_grad():
            for x,delta in loaders['test']:
                _,values=metrics_loss(model,x.cuda().contiguous(memory_format=torch.channels_last),delta.cuda(),config)
                values_all.append(values)
        write_json(HERE/'test-metrics.json',{k:sum(v[k] for v in values_all)/len(values_all) for k in values_all[0]})
        update('complete')
    except BaseException as exc:
        update('failed',error=repr(exc));raise


if __name__=='__main__':main()

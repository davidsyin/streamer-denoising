"""PyTorch CC architecture with unit-sum kernels and folding at all boundaries."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def symmetric_pad(x, width):
    # TensorFlow SYMMETRIC includes the edge pixel (torch reflect excludes it).
    x=torch.cat((x[...,:width].flip(-1),x,x[...,-width:].flip(-1)),dim=-1)
    return torch.cat((x[...,:width,:].flip(-2),x,x[...,-width:,:].flip(-2)),dim=-2)


def fold_halo(x, width):
    """Return every bit of the outgoing halo to the domain, including corners."""
    center=x[...,width:-width,:]
    h=center.shape[-2]
    y=torch.cat((center[...,:width,:]+x[...,:width,:].flip(-2),
                 center[...,width:h-width,:],
                 center[...,-width:,:]+x[...,-width:,:].flip(-2)),dim=-2)
    center=y[...,width:-width]
    w=center.shape[-1]
    return torch.cat((center[...,:width]+y[...,:width].flip(-1),
                      center[...,width:w-width],
                      center[...,-width:]+y[...,-width:].flip(-1)),dim=-1)


class ChargeConserving(nn.Module):
    def __init__(self, filters=12, l=6, m=4, checkpoint_partition=True):
        super().__init__()
        self.filters,self.l,self.m=filters,l,m
        self.checkpoint_partition=checkpoint_partition
        self.conv1=nn.Conv2d(1,filters//4,2*m+1)
        self.conv2=nn.Conv2d(filters//4+1,filters//2,2*m+1)
        self.conv3=nn.Conv2d(filters//2+1,filters,2*m+1)
        self.norm=nn.LayerNorm(filters,eps=1e-3)
        a=torch.arange(-l,l+1,dtype=torch.float32)
        g=torch.exp(-.5*(a/(l/3))**2);k=g[:,None]*g[None,:];k/=k.sum()
        self.weight=nn.Parameter(k[None,None].repeat(filters,1,1,1))
        for layer in (self.conv1,self.conv2,self.conv3):
            nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)

    def partition(self,q):
        x=F.leaky_relu(self.conv1(symmetric_pad(q,self.m)),.1)
        x=F.leaky_relu(self.conv2(symmetric_pad(torch.cat((x,q),1),self.m)),.1)
        x=F.leaky_relu(self.conv3(symmetric_pad(torch.cat((x,q),1),self.m)),.1)
        x=self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)
        return q*torch.softmax(x,dim=1)

    def kernels(self):
        # Normalization has no additive epsilon that could reduce total charge.
        w=self.weight-self.weight.amin(dim=(-2,-1),keepdim=True).clamp(max=0)
        total=w.sum(dim=(-2,-1),keepdim=True)
        return torch.where(total>0,w/total.clamp_min(torch.finfo(w.dtype).tiny),
                           torch.full_like(w,1/w.shape[-1]**2))

    def forward(self,density):
        if min(density.shape[-2:])<2*self.l:
            raise ValueError('Grid too small for the boundary fold')
        r=(torch.arange(density.shape[-1],device=density.device,dtype=density.dtype)+.5)[None,None,None,:]
        q=density*r
        p=(checkpoint(self.partition,q,use_reentrant=False)
           if self.training and self.checkpoint_partition else self.partition(q))
        # A full convolution retains outgoing charge before the boundary fold.
        convolved=F.conv2d(p,self.kernels(),padding=2*self.l,groups=self.filters)
        return fold_halo(convolved,self.l).sum(dim=1,keepdim=True)/r

    def regularization(self,n=128):
        w=self.kernels()[:,0]
        spectrum=torch.fft.fft2(w,s=(n,n))
        phase=torch.exp(2j*torch.pi*torch.arange(n,device=w.device)*self.l/n)
        spectrum=spectrum*phase[:,None]*phase[None,:]
        return F.relu(-spectrum.real).mean()*self.filters


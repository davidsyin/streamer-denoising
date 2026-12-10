"""Load the official Restormer architecture directly; checkpoint activations only."""
import importlib.util
from pathlib import Path
import types
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ARCH = Path(__file__).resolve().parent.parent/'Restormer/basicsr/models/archs/restormer_arch.py'
spec = importlib.util.spec_from_file_location('official_restormer', ARCH)
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


class ChargeRestormer(official.Restormer):
    """Official encoder/decoder with a one-channel charge head and charge skip.

    Upstream's final output + inp_img would broadcast a one-channel head over
    all three inputs. Explicitly select the charge residual instead.
    """
    def forward(self, inp_img):
        out1=self.encoder_level1(self.patch_embed(inp_img))
        out2=self.encoder_level2(self.down1_2(out1))
        out3=self.encoder_level3(self.down2_3(out2))
        latent=self.latent(self.down3_4(out3))
        dec3=self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(latent),out3],1)))
        dec2=self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(dec3),out2],1)))
        dec1=self.decoder_level1(torch.cat([self.up2_1(dec2),out1],1))
        return self.output(self.refinement(dec1))+inp_img[:,:1]


def depthwise_forward(self, x):
    # CUDA's depthwise kernel uses 32-bit indexing. Split independent channels
    # only when a full-grid activation exceeds that limit; spatial attention
    # and every convolution's full spatial domain remain unchanged.
    if x.numel() < 2**31:
        return self._conv_forward(x,self.weight,self.bias)
    parts=[]
    for start in range(0,self.in_channels,32):
        end=min(start+32,self.in_channels)
        bias=None if self.bias is None else self.bias[start:end]
        parts.append(F.conv2d(x[:,start:end].contiguous(),self.weight[start:end],bias,
                             self.stride,self.padding,self.dilation,end-start))
    return torch.cat(parts,dim=1)


def build_model(config, activation_checkpoint=True):
    if config['architecture']['out_channels']!=1 or config['architecture'].get('dual_pixel_task',False):
        raise ValueError('ChargeRestormer requires one output and the standard denoising path')
    model = ChargeRestormer(**config['architecture'])
    for module in model.modules():
        if isinstance(module,torch.nn.Conv2d) and module.groups==module.in_channels==module.out_channels and module.groups>1:
            module.forward=types.MethodType(depthwise_forward,module)
    if activation_checkpoint:
        # Checkpoint each whole stage and each constituent block. Nested checkpoints
        # bound the memory both during the original forward and recomputation.
        for name in ('encoder_level1','encoder_level2','encoder_level3','latent',
                     'decoder_level3','decoder_level2','decoder_level1','refinement'):
            stage = getattr(model,name)
            def forward(self,x):
                def run(z):
                    for block in self:
                        z = checkpoint(block,z,use_reentrant=False) if torch.is_grad_enabled() else block(z)
                    return z
                return checkpoint(run,x,use_reentrant=False) if torch.is_grad_enabled() else run(x)
            stage.forward = types.MethodType(forward,stage)
    return model

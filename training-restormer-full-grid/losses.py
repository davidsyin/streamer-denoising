"""Charge-only denoising with total charge and finite-volume cell-current losses."""
import math
import torch


def face_currents(rho, velocity, radius_m, length_m):
    """Shared face currents oriented in +r/+z, in amperes.

    Interior J=rho*v is averaged to faces. Exterior J is extrapolated from the
    nearest cell. Axis flux vanishes because its cylindrical face area is zero.
    """
    h,w=rho.shape[-2:];dr=radius_m/w;dz=length_m/h
    jr,jz=rho*velocity[:,0],rho*velocity[:,1]
    radial_faces=torch.arange(w+1,device=rho.device,dtype=rho.dtype)*dr
    radial_area=2*math.pi*radial_faces*dz
    axial_area=math.pi*dr**2*(2*torch.arange(w,device=rho.device,dtype=rho.dtype)+1)
    fr=torch.cat([jr[:,:,:1],.5*(jr[:,:,:-1]+jr[:,:,1:]),jr[:,:,-1:]],dim=-1)*radial_area
    fz=torch.cat([jz[:,:1],.5*(jz[:,:-1]+jz[:,1:]),jz[:,-1:]],dim=-2)*axial_area
    return fr,fz


def cell_currents(rho, velocity, radius_m, length_m):
    fr,fz=face_currents(rho,velocity,radius_m,length_m)
    faces=(-fr[:,:,:-1],fr[:,:,1:],-fz[:,:-1],fz[:,1:])
    outgoing=sum(torch.relu(f) for f in faces)
    incoming=sum(torch.relu(-f) for f in faces)
    net=fr[:,:,1:]-fr[:,:,:-1]+fz[:,1:]-fz[:,:-1]
    return incoming,outgoing,net


def loss_components(predicted_normalized, clean, normalization, config):
    if predicted_normalized.shape[1]!=1 or clean.shape[1]!=3:
        raise ValueError('Expected one predicted charge channel and clean rho/vr/vz auxiliaries')
    predicted=predicted_normalized[:,0].float()*normalization['std'][0]+normalization['mean'][0]
    target=clean[:,0]
    # velocity is unmodified
    velocity=clean[:,1:]
    noise=float(normalization['noise_rms'][0])
    current_scale=float(normalization['cell_current_noise_rms_A'])
    if noise<=0 or current_scale<=0:
        raise ValueError('Training-only charge and face-current noise scales must be positive')
    error=(predicted-target)/noise
    charge_mse=error.square().mean()
    h,w=target.shape[-2:]
    radial=torch.arange(w,device=clean.device,dtype=torch.float64)+.5
    q_error=(error.double()*radial).sum((-2,-1))/(h*radial.sum())
    charge_integral=q_error.square().mean()
    actual=cell_currents(predicted,velocity,config['radius_m'],config['length_m'])
    reference=cell_currents(target,velocity,config['radius_m'],config['length_m'])
    incoming_error=(actual[0]-reference[0])/current_scale
    outgoing_error=(actual[1]-reference[1])/current_scale
    incoming_mse=incoming_error.square().mean()
    outgoing_mse=outgoing_error.square().mean()
    cell_current_loss=.5*(incoming_mse+outgoing_mse)
    objectives=dict(charge_mse=charge_mse,charge_integral_loss=charge_integral,
                    cell_current_loss=cell_current_loss)
    loss=sum(config['loss_weights'][k]*v for k,v in objectives.items())
    with torch.no_grad():
        net_error=actual[2]-reference[2]
        volume=math.pi*config['radius_m']**2*config['length_m']
        metrics=dict(**objectives,loss=loss,cell_current_in_mse=incoming_mse,
                     cell_current_out_mse=outgoing_mse,
                     cell_current_net_mse=(net_error/current_scale).square().mean(),
                     cell_current_net_rmse_A=net_error.square().mean().sqrt(),
                     cell_current_in_rmse_A=incoming_mse.sqrt()*current_scale,
                     cell_current_out_rmse_A=outgoing_mse.sqrt()*current_scale,
                     charge_error_C=q_error.abs().max()*volume*noise)
    return loss,metrics

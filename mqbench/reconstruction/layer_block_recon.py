import torch
from mqbench.reconstruction.loss_function import LossFunction
from utils.data_utils import save_inp_oup_data
import torch.nn.intrinsic.qat as nniqat
import numpy as np
import json
import datetime
from analyse.measure import *

_ADAROUND_SUPPORT_TYPE = (torch.nn.Conv2d, torch.nn.Linear)
_FUSED_TYPE = (nniqat.ConvBnReLU2d, nniqat.ConvBn2d)
_WEIGHTS_MODULE_TYPE = (torch.nn.Conv2d, torch.nn.Linear)

def layer_reconstruction(name, model, layer, teacher_model, T_module, cali_data: torch.Tensor,
                         batch_size: int = 32, iters: int = 20000, weight: float = 0.001, opt_mode: str = 'mse',
                         asym: bool = False, include_act_func: bool = True, b_range: tuple = (20, 2),
                         warmup: float = 0.0, act_quant: bool = False, weight_quant: bool = False, lr: float = 4e-5, p: float = 2.0,
                         multi_gpu: bool = False, last_stage:bool = False,
                         prob: float = 1.0, round_mode: str = 'learned_hard_sigmoid'):
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, layer.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=0.)

    device = "cuda"
    model = model.to(device)
    teacher_model = teacher_model.to(device)

    # Save data before optimizing the rounding
    cached_inps, cached_outs = save_inp_oup_data(model, layer, teacher_model, T_module,
                                                 cali_data, asym, act_quant, weight_quant, batch_size, last_stage=last_stage)
    if cached_inps == None or cached_outs == None:
        print()
        return False
    cached_grads = None
    layer.train()
    for i in range(iters):
        idx = torch.randperm(cached_inps.size(0))[:batch_size]
        cur_inp = cached_inps[idx].to(device)
        cur_out = cached_outs[idx].to(device)
        #cur_grad = cached_grads[idx] if opt_mode != 'mse' else None

        optimizer.zero_grad()
        out_quant = layer(cur_inp)
        err = torch_mean_square_error(cur_out, out_quant)
        if i == 0:
            print(err.item(), end="-->")
        err.backward(retain_graph=True)

        optimizer.step()
        if scheduler:
            scheduler.step()
    print(f"err: {err.item()}")
    return True


def to_device(data, device='cpu'):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        for key in data:
            data[key] = to_device(data[key], device)
        return data
    elif isinstance(data, list):
        for idx, _ in enumerate(data):
            data[idx] = to_device(data[idx], device)
        return data
    else:
        return data
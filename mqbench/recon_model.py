import torch
import torch.nn as nn
from mqbench.quant_modules import QuantConv2d, QuantLinear

from mqbench.fake_quantize import *
from mqbench.reconstruction.layer_block_recon import layer_reconstruction

def recon_model(model, teacher_model, **kwargs):
    q_model = model
    fp_model = teacher_model

    def recon_model(model: nn.Module, teacher_model: nn.Module):
        for a, b in zip(model.named_children(), teacher_model.named_children()):
            name, module = a
            _, T_module = b
            if isinstance(module, (QuantConv2d,QuantLinear)):#
                print('Reconstruction for layer {}:'.format(name), end=" ")
                layer_reconstruction(name, q_model, module, fp_model, T_module, **kwargs) # Radically reconstruct the model of a layer
            else:
                recon_model(module, T_module)

    recon_model(q_model, fp_model)





from rtdetr.nn.common import ConvNormLayer

import torch.nn as nn
import torch



def fuse_model(model):
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, ConvNormLayer):  # Make sure that the ConvNormLayer is defined
            # Get the module inside the ConvNormLayer
            internal_modules = list(module.modules())[1:]  # Skip yourself and just get the submodules
            if len(internal_modules) == 3 and \
               isinstance(internal_modules[0], nn.Conv2d) and \
               isinstance(internal_modules[1], nn.BatchNorm2d) and \
               isinstance(internal_modules[2], nn.ReLU):
                torch.quantization.fuse_modules(module, ['conv','norm','act'], inplace=True)
                count = count + 1
            if len(internal_modules) == 3 and \
               isinstance(internal_modules[0], nn.Conv2d) and \
               isinstance(internal_modules[1], nn.BatchNorm2d) and \
               isinstance(internal_modules[2], nn.Identity):
                torch.quantization.fuse_modules(module, ['conv','norm'], inplace=True)
                count = count + 1
            if len(internal_modules) == 3 and \
               isinstance(internal_modules[0], nn.Conv2d) and \
               isinstance(internal_modules[1], nn.BatchNorm2d) and \
               isinstance(internal_modules[2], nn.SiLU):
                torch.quantization.fuse_modules(module, ['conv','norm'], inplace=True)
                count = count + 1
        if isinstance(module, nn.Sequential):
            internal_modules = list(module.modules())[1:]
            if len(internal_modules) == 2 and \
                    isinstance(internal_modules[0], nn.Conv2d) and \
                    isinstance(internal_modules[1], nn.BatchNorm2d):
                if 'encoder' in name:
                    torch.quantization.fuse_modules(module, ['0', '1'], inplace=True)
                    count = count + 1
                else:
                    torch.quantization.fuse_modules(module, ['conv', 'norm'], inplace=True)
                    count = count + 1



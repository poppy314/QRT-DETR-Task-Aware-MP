"""Forward output recorder based on PyTorch forward hooks."""

import torch
import torch.nn as nn

from mqbench.quant_modules import QuantConv2d, QuantLinear


SUPPORTED_LAYER_TYPES = (nn.Conv2d, nn.Linear, QuantConv2d, QuantLinear)


class ForwardOutputRecorder:
    """Record outputs from selected layers during forward."""

    def __init__(self, model, layer_names):
        self.model = model
        self.layer_names = set(layer_names)
        self.outputs = {}
        self.handles = []
        self._register()

    def _make_hook(self, layer_name):
        def hook(_module, _inputs, output):
            self.outputs[layer_name] = self._detach_output(output)

        return hook

    def _detach_output(self, output):
        if torch.is_tensor(output):
            return output.detach().cpu()
        if isinstance(output, (list, tuple)):
            return type(output)(self._detach_output(item) for item in output)
        if isinstance(output, dict):
            return {
                key: self._detach_output(value)
                for key, value in output.items()
            }
        return output

    def _register(self):
        named_modules = dict(self.model.named_modules())
        for layer_name in self.layer_names:
            module = named_modules.get(layer_name)
            if module is None:
                continue
            if not isinstance(module, SUPPORTED_LAYER_TYPES):
                continue
            handle = module.register_forward_hook(self._make_hook(layer_name))
            self.handles.append(handle)

    def clear(self):
        self.outputs.clear()

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

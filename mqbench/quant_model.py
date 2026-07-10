import torch.nn as nn
from mqbench.quant_modules import QuantConv2d, QuantLinear
from typing import Dict
from mqbench.utils.scheme import QuantizeScheme
from mqbench.observer import *
from mqbench.fake_quantize import *
from mqbench.utils.utils import ModuleHook
from torch.nn.modules.linear import NonDynamicallyQuantizableLinear
import functools

ObserverDict = {
    'MinMaxObserver':           MinMaxObserver,                                    # noqa: E241
    'EMAMinMaxObserver':        EMAMinMaxObserver,        # More general choice.   # noqa: E241
    'MinMaxFloorObserver':      MinMaxFloorObserver,      # For Vitis HW           # noqa: E241
    'PoTModeObserver':          PoTModeObserver,   # For Vitis HW           # noqa: E241
    'EMAQuantileObserver':      EMAQuantileObserver,      # Quantile observer.     # noqa: E241
    'ClipStdObserver':          ClipStdObserver,          # Usually used for DSQ.  # noqa: E241
    'LSQObserver':              LSQObserver,              # Usually used for LSQ.  # noqa: E241
    'MSEObserver':              MSEObserver,                                       # noqa: E241
    'EMAMSEObserver':           EMAMSEObserver,                                    # noqa: E241
}

FakeQuantizeDict = {
    'FixedFakeQuantize': FixedFakeQuantize,      # Unlearnable scale/zeropoint  # noqa: E241
    'LearnableFakeQuantize': LearnableFakeQuantize,  # Learnable scale/zeropoint    # noqa: E241
    'NNIEFakeQuantize':      NNIEFakeQuantize,       # Quantize function for NNIE   # noqa: E241
    'DoReFaFakeQuantize':    DoReFaFakeQuantize,     # Dorefa                       # noqa: E241
    'DSQFakeQuantize':       DSQFakeQuantize,        # DSQ                          # noqa: E241
    'PACTFakeQuantize':      PACTFakeQuantize,       # PACT                         # noqa: E241
    'TqtFakeQuantize':       TqtFakeQuantize,        # TQT                          # noqa: E241
    'AdaRoundFakeQuantize':  AdaRoundFakeQuantize,   # AdaRound                     # noqa: E241
    'QDropFakeQuantize':     QDropFakeQuantize,      # BRECQ & QDrop                # noqa: E241
}

def create_quantizer(extra_qparams: Dict):
    w_observer = extra_qparams.get('w_observer', None)
    if w_observer:
        assert w_observer in ObserverDict, \
            'Do not support observer name: {}'.format(w_observer)
        w_observer = ObserverDict[w_observer]
    a_observer = extra_qparams.get('a_observer', None)
    if a_observer:
        assert a_observer in ObserverDict, \
            'Do not support observer name: {}'.format(a_observer)
        a_observer = ObserverDict[a_observer]
    w_fakequantize = extra_qparams.get('w_fakequantize', None)
    if w_fakequantize:
        assert w_fakequantize in FakeQuantizeDict, \
            'Do not support fakequantize name: {}'.format(w_fakequantize)
        w_fakequantize = FakeQuantizeDict[w_fakequantize]
    a_fakequantize = extra_qparams.get('a_fakequantize', None)
    if a_fakequantize:
        assert a_fakequantize in FakeQuantizeDict, \
            'Do not support fakequantize name: {}'.format(a_fakequantize)
        a_fakequantize = FakeQuantizeDict[a_fakequantize]

    w_qscheme = QuantizeScheme(**extra_qparams['w_qscheme'])
    a_qscheme = QuantizeScheme(**extra_qparams['a_qscheme'])
    w_fakeq_params = extra_qparams.get('w_fakeq_params', {})
    a_fakeq_params = extra_qparams.get('a_fakeq_params', {})
    print('Weight Qconfig:\n    FakeQuantize: {} Params: {}\n'
          '    Oberver:      {} Params: {}'.format(w_fakequantize.__name__, w_fakeq_params,
                                                   w_observer.__name__, str(w_qscheme)))
    print('Activation Qconfig:\n    FakeQuantize: {} Params: {}\n'
          '    Oberver:      {} Params: {}'.format(a_fakequantize.__name__, a_fakeq_params,
                                                   a_observer.__name__, str(a_qscheme)))
    # Create quantizer
    w_fakequantize_instance = w_fakequantize(w_observer,**w_qscheme.to_observer_params(),**w_fakeq_params)
    a_fakequantize_instance = a_fakequantize(a_observer,**a_qscheme.to_observer_params(),**a_fakeq_params)
    return w_fakequantize_instance,a_fakequantize_instance


def get_to_be_replaced_modules(model):
    modules = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            module = ModuleHook(name, m)
            modules.append(module)
        elif isinstance(m, nn.Linear):
            module = ModuleHook(name, m)
            modules.append(module)
    return modules


def quant_model(model, qconfig_dict,preserve_modules):
    wrapped_modules = []
    # Configure quantizers and observers according to qconfig
    w_quantizer,a_quantizer = create_quantizer(qconfig_dict)
    module_dict = {}
    for name, m in model.named_modules():
        if name in preserve_modules:
            continue
        module_dict[name] = m
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            raise RuntimeError(f"father module {father_name} not found")

        if isinstance(m, nn.Conv2d):
            # Embedding Layer
            idx = idx + 1 if idx != 0 else idx
            new_m = QuantConv2d(
                m.in_channels, m.out_channels,m.kernel_size,
                m.stride,m.padding,m.dilation,
                m.groups, m.bias is not None,
                w_quantizer,a_quantizer
            )
            new_m.weight.data = m.weight.data
            new_m.bias = m.bias
            setattr(father_module, name[idx:], new_m)
            module = ModuleHook(name, new_m)
            wrapped_modules.append(module)
        elif isinstance(m, nn.Linear) and not isinstance(m, NonDynamicallyQuantizableLinear):
            idx = idx + 1 if idx != 0 else idx
            new_m = QuantLinear(m.in_features, m.out_features, w_quantizer,a_quantizer)
            new_m.weight.data = m.weight.data
            new_m.bias = m.bias
            setattr(father_module, name[idx:], new_m)
            module = ModuleHook(name, new_m)
            wrapped_modules.append(module)
    return wrapped_modules


def set_quant_state(model, act_quant=False, weight_quant=False):
    for m in model.modules():
        if isinstance(m, (QuantConv2d, QuantLinear)):
            m.set_quant_state(act_quant, weight_quant)
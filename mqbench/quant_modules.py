import copy

import torch.nn
import torch.nn as nn
import torch.nn.functional as F


class QuantConv2d(nn.Conv2d):
    """
    Class to quantize weights of given convolutional layer
    """
    def __init__(self,
                in_channels: int,
                out_channels: int,
                kernel_size,
                stride=1,
                padding=0,
                dilation=1,
                groups: int = 1,
                bias: bool = True,
                w_quantizer = None,   # Quantizer of weights
                a_quantizer = None):  #Activates the quantizer of the value
        super(QuantConv2d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.w_quantizer = copy.deepcopy(w_quantizer)
        self.a_quantizer = copy.deepcopy(a_quantizer)
        self.name = "QuantConv2d"
        self.use_input_quant = True
        self.use_weight_quant = True

    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant

    # def __repr__(self):
    #     return super(QuantConv2d, self).__repr__() + self.w_quantizer.extra_repr()+self.a_quantizer.extra_repr()

    def forward(self, x):
        if not self.use_input_quant:
            self.a_quantizer.disable_fake_quant()
        if not self.use_weight_quant:
            self.w_quantizer.disable_fake_quant()
        x1 = self.a_quantizer(x)
        w1 = self.w_quantizer(self.weight)
        out = F.conv2d(
            x1,
            w1,
            self.bias, 
            self.stride, 
            self.padding, 
            self.dilation, 
            self.groups
        )
        return out


class QuantLinear(nn.Linear):
    """
    Class to quantize weights of given Linear layer
    """
    def __init__(self,
                 in_features,
                 out_features,
                 w_quantizer=None,  #  Quantizer of weights
                 a_quantizer=None):  #Activates the quantizer of the value
        super(QuantLinear, self).__init__(in_features, out_features)
        self.w_quantizer = copy.deepcopy(w_quantizer)
        self.a_quantizer = copy.deepcopy(a_quantizer)
        self.name = "QuantLinear"
        self.use_input_quant = True
        self.use_weight_quant = True

    def __repr__(self):
        return super(QuantLinear, self).__repr__() + self.w_quantizer.extra_repr()+self.a_quantizer.extra_repr()

    def set_quant_state(self, input_quant=False, weight_quant=False):
        self.use_input_quant = input_quant
        self.use_weight_quant = weight_quant

    def forward(self, x):
        """
        using quantized weights to forward input x
        """
        if not self.use_input_quant:
            self.a_quantizer.disable_fake_quant()
        if not self.use_weight_quant:
            self.w_quantizer.disable_fake_quant()
        x1 = self.a_quantizer(x)
        w1 = self.w_quantizer(self.weight)
        out = F.linear(x1, w1, bias=self.bias)
        return out



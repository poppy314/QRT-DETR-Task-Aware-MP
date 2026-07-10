from functools import partial

import torch

class StopForwardException(Exception):
    """
    Used to throw and catch an exception to stop traversing the graph
    """
    pass


class DataSaverHook:
    """
    Forward hook that stores the input and output of a layer/block
    """
    def __init__(self, store_input=False, store_output=False):
        self.store_input = store_input
        self.store_output = store_output

        self.input_store = None
        self.output_store = None

    def __call__(self, module, input_batch, output_batch):
        if self.store_input:
            self.input_store = input_batch
        if self.store_output:
            self.output_store = output_batch

#Register a hook on a given module before loading a state dictionary. This hook is called before the model loads the state dictionary.
# Use the partial function to bind the self.hook_fn method to the module parameter, and then register the bound function as a hook.
class PerChannelLoadHook:
    def __init__(self, module, hook_param=["scale", "zero_point"]):
        self.hook = module._register_load_state_dict_pre_hook(partial(self.hook_fn, module=module))
        self.hook_param = hook_param

    # hook_fn(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs, module)
    # parameters:
    # state_dict:A state dictionary to load.
    # prefix: The prefix of the key in the state dictionary is used to locate the parameters of a specific module.
    # local_metadata: Metadata related to the state dictionary.
    # strict:A boolean value that indicates whether the state dictionary should be loaded with a strict match key.
    # missing_keys, unexpected_keys, error_msgs: They are used to record missing keys, unexpected keys, and error messages, respectively.
    # module:The module that triggers the hook.
    #function:
    # Check the ch_axis property of the module, if it is -1, it means that there is no per-channel parameter, and it is returned directly.
    #Iterate through the module's parameters and buffers, and if their names are in the hook_param list, try to find the corresponding parameters in the state dictionary.
    #If a corresponding parameter is found, and its shape does not match the shape of the current parameter in the module, reset the current parameter to a full 1 tensor with the same shape as the parameter in the state dictionary, the same data type, and the same device¡£
    def hook_fn(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
                module):
        if module.ch_axis == -1:
            # no per-channel parameters
            return
        for module_key, param in module._parameters.items():
            if module_key not in self.hook_param:
                continue
            candidate = prefix + module_key
            if candidate in state_dict:
                input_param = state_dict[candidate]
                if param.shape != input_param.shape:
                    param.data = torch.ones_like(input_param, dtype=param.dtype, device=param.device)
        for module_key, param in module._buffers.items():
            if module_key not in self.hook_param:
                continue
            candidate = prefix + module_key
            if candidate in state_dict:
                input_param = state_dict[candidate]
                if param.shape != input_param.shape:
                    param.data = torch.ones_like(input_param, dtype=param.dtype, device=param.device)

    def close(self):
        self.hook.remove()

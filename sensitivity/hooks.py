"""Forward hook helpers for layer sensitivity analysis."""


class ActivationRecorder:
    """Collect layer outputs during calibration or evaluation."""

    def __init__(self):
        self.records = {}
        self.handles = []

    def add(self, name, module):
        def hook(_, __, output):
            self.records[name] = output.detach().cpu()

        self.handles.append(module.register_forward_hook(hook))

    def clear(self):
        self.records.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

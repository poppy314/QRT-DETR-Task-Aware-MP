import argparse
import os
import copy
import yaml
from rtdetr.model_solver import config_model,config_solver
from mqbench.quant_model import *
from mqbench.utils.state import *
from mqbench.recon_model import *
from utils.fuse import fuse_model
from rtdetr.misc import dist
from utils.hook import put_hook,save_inp_oup_data
import time
from datetime import timedelta
import logging
import sys
import datetime


qconfig = {
    'w_observer': 'EMAMSEObserver',  # custom weight observer
    'a_observer': 'EMAMSEObserver',  # xcustom activation observer
    'w_fakequantize': 'FixedFakeQuantize',  # custom weight fake quantize function
    'a_fakequantize': 'FixedFakeQuantize',  # custom activation fake quantize function
    'w_qscheme': {
        'bit': 6,  # custom bitwidth for weight,
        'symmetry': True,  # custom whether quant is symmetric for weight,
        'per_channel': False,  # custom whether quant is per-channel or per-tensor for weight,
        'pot_scale': False,  # custom whether scale is power of two for weight.
    },
    'a_qscheme': {
        'bit': 6,  # custom bitwidth for activation,
        'symmetry': True,  # custom whether quant is symmetri在c for activation,
        'per_channel': False,  # custom whether quant is per-channel or per-tensor for activation,
        'pot_scale': False,  # custom whether scale is power of two for activation.
    }
}

preserve_modules = ['backbone.conv1.conv1_1.conv.0','decoder.dec_score_head.2']#First and tail layers

class StreamToLogger:
    """将标准输出/错误流重定向到logger"""
    def __init__(self, logger: logging.Logger, log_level: int):
        self.logger = logger
        self.log_level = log_level
        self.linebuf = ""
    def write(self, buf: str) -> None:
        for line in buf.rstrip().splitlines():
            self.logger.log(self.log_level, line.rstrip())
    def flush(self) -> None:
        pass  
def main(args):
    current_date = datetime.date.today().strftime("%Y-%m-%d")
    log_filename = args.logdir + f"{current_date}.log"
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.DEBUG)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    sys.stdout = StreamToLogger(logger, logging.INFO)
    sys.stderr = StreamToLogger(logger, logging.ERROR)

    print("config rtdetr model based on config...")
    _, ext = os.path.splitext(args.config)
    assert ext in ['.yml', '.yaml'], "only support yaml files for now"
    with open(args.config, 'r', encoding='utf-8') as file:
        cfg = yaml.safe_load(file)
        if cfg is None:
            return {}
    cfg['tuning'] = args.tuning
    cfg['resume'] = args.resume
    model = config_model(cfg)
    solver = config_solver(cfg, model)

    print("import pre_trained weight from resume...")
    if cfg['resume']:  # Whether to import the weights of an existing model
        path = cfg['resume']
        print(f'resume from {path}')
        solver.resume(path)

    # The network quantization operator is replaced based on the quantization config
    fp_model = solver.ema.module if solver.ema else solver.model
    fuse_model(fp_model)# Operator fusion research content ===
    q_model = copy.deepcopy(fp_model)
    # Complete the encapsulation of the network, and replace different operators with different operator types from the get_module in configs
    print("The preservation layers are:")
    print(preserve_modules)

    wrapped_modules = quant_model(q_model, qconfig,preserve_modules)
    # Perform network calibration
    solver.setup(q_model)
    enable_calibration(q_model)
    solver.calib()
    t1 = time.time()
    enable_quantization(q_model)
    # enable reconstruction
    if args.reconstruction:
        # get ready for calib dataset
        calib_dataloader = dist.warp_loader(solver.calib_dataloader, \
                                            shuffle=solver.calib_dataloader.shuffle)
        device = "cuda"
        for data, target in calib_dataloader:
            calib_data = data.to(device)
        stage = 2
        opt_mode = 'mse'
        iters = 20000
        print(f"{stage} Stage, loss is {opt_mode}, {iters} iterations:")
        print("Stage One, Q-Act, FP-W")
        set_quant_state(q_model, act_quant=False, weight_quant=True)
        kwargs = dict(cali_data=calib_data, asym=True, warmup=0.2,
                      act_quant=True, weight_quant=False,
                      opt_mode=opt_mode, batch_size=2, iters=iters,
                      weight=0.01, b_range=[20, 2], prob=1.0,

                      round_mode='learned_hard_sigmoid')
        recon_model(q_model, fp_model, **kwargs)
        print("Stage Two, Q-Act, Q-W")
        set_quant_state(q_model, act_quant=True, weight_quant=True)
        kwargs = dict(cali_data=calib_data, asym=True, warmup=0.2,
                      act_quant=True, weight_quant=True,
                      opt_mode=opt_mode, batch_size=2, iters=iters,
                      weight=0.01, b_range=[20, 2], prob=1.0,
                      round_mode='learned_hard_sigmoid')
        recon_model(q_model, fp_model, **kwargs)

    t2 = time.time() - t1
    total_time_str = str(timedelta(seconds=int(t2)))
    print('The time is {}'.format(total_time_str))

    # Take the test
    enable_quantization(q_model)
    solver.val()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='rtdetr/config.yml')
    parser.add_argument('--resume', '-r', type=str, default='pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth')
    parser.add_argument('--logdir', '-l', type=str, default='analyse/')
    parser.add_argument('--tuning', '-t', type=str, )
    parser.add_argument('--reconstruction', '-rec', type=str, default=True)
    parser.add_argument('--test-only', action='store_true', default=True, )
    parser.add_argument('--amp', action='store_true', default=False, )
    parser.add_argument('--seed', type=int, help='seed', default = 3)
    args = parser.parse_args()
    main(args)




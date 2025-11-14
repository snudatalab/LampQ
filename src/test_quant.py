import os
import sys
import torch
from torch import nn
import numpy as np
from functools import partial
import argparse
import importlib
import timm
import copy
import time
import random

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import utils.datasets as mydatasets
from utils.calibrator import QuantCalibrator
from utils.block_recon import BlockReconstructor
from utils.wrap_net import wrap_modules_layer_wise, wrap_reparamed_modules_in_net, assign_block_idx
from utils.test_utils import validate
from utils.others import load_bits_from_ilp, scaling, seed_all
from datetime import datetime
import logging

while True:
    try:
        timestamp = datetime.now()
        formatted_timestamp = timestamp.strftime("%Y%m%d_%H%M%S")
        root_path = './checkpoints/quant_result/{}'.format(formatted_timestamp)
        os.makedirs(root_path)
        break
    except FileExistsError:
        time.sleep(10)
logging.basicConfig(level=logging.INFO,
                    format='%(message)s',
                    handlers=[
                        logging.FileHandler('{}/output.log'.format(root_path)),
                        logging.StreamHandler()
                    ])


import builtins
original_print = builtins.print
def custom_print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    original_print(*args, **kwargs)
builtins.print = custom_print

def get_args_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", default="deit_small",
                        choices=['vit_tiny', 'vit_small', 'vit_base', 'vit_large',
                                 'deit_tiny', 'deit_small', 'deit_base', 
                                 'swin_tiny', 'swin_small', 'swin_base', 'swin_base_384'],
                        help="model")
    parser.add_argument('--config', type=str, default="./configs/3bit.py",
                        help="File path to import Config class from")
    parser.add_argument('--dataset', default="/path/to/imagenet/dataset",
                        help='path to dataset')
    parser.add_argument("--calib-size", default=argparse.SUPPRESS,
                        type=int, help="size of calibration set")
    parser.add_argument("--calib-batch-size", default=argparse.SUPPRESS,
                        type=int, help="batchsize of calibration set")
    parser.add_argument("--val-batch-size", default=200,
                        type=int, help="batchsize of validation set")
    parser.add_argument("--num-workers", default=8, type=int,
                        help="number of data loading workers (default: 8)")
    parser.add_argument("--device", default="cuda", type=str, help="device")
    
    calibrate_mode_group = parser.add_mutually_exclusive_group()
    calibrate_mode_group.add_argument('--calibrate', action='store_true', help="Calibrate the model")
    calibrate_mode_group.add_argument('--load-calibrate-checkpoint', type=str, default=None, help="Path to the calibrated checkpoint.")
    parser.add_argument('--test-calibrate-checkpoint', action='store_true', help='validate the calibrated checkpoint.')

    parser.add_argument("--print-freq", default=50, type=int, help="print frequency")
    parser.add_argument("--seed", default=5, type=int, help="seed")
    
    parser.add_argument('--iter', type=int, default=2)
    parser.add_argument('--bit', type=int, default=3)
    
    return parser


def get_cur_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_model(model, args, cfg, mode='calibrate'):
    assert mode in ['calibrate', 'optimize']
    if mode == 'calibrate':
        auto_name = '{}_w{}_a{}_s{}_calibsize_{}.pth'.format(
            args.model, cfg.w_bit, cfg.a_bit, cfg.s_bit, cfg.calib_size)
    else:
        auto_name = '{}_w{}_a{}_s{}_optimsize_{}.pth'.format(
            args.model, cfg.w_bit, cfg.a_bit, cfg.s_bit, cfg.optim_size)
    save_path = os.path.join(root_path, auto_name)

    logging.info(f"Saving checkpoint to {save_path}")
    torch.save(model.state_dict(), save_path)


def load_model(model, args, device, mode='calibrate'):
    assert mode in ['calibrate', 'optimize']
    ckpt_path = args.load_calibrate_checkpoint if mode == 'calibrate' else args.load_optimize_checkpoint
    for name, module in model.named_modules():
        if hasattr(module, 'mode'):
            module.calibrated = True
            module.mode = 'quant_forward'
        if isinstance(module, nn.Linear) and 'reduction' in name:
            module.bias = nn.Parameter(torch.zeros(module.out_features))
        quantizer_attrs = ['a_quantizer', 'w_quantizer', 'A_quantizer', 'B_quantizer']
        for attr in quantizer_attrs:
            if hasattr(module, attr):
                getattr(module, attr).inited = True
    ckpt = torch.load(ckpt_path)
    result = model.load_state_dict(ckpt, strict=False)
    logging.info(str(result))
    model.to(device)
    model.eval()
    return model


def finish_training(model):
    for name, module in model.named_modules():
        if hasattr(module, 'mode') and hasattr(module, 'reparam_bias'):
            module.reparam_bias()

def update_bits(args, calib_loader, temp_model, full_model, qkvs, projs, fc1s, fc2s, device):
    
    new_qkvs = copy.deepcopy(qkvs)
    new_projs = copy.deepcopy(projs)
    new_fc1s = copy.deepcopy(fc1s)
    new_fc2s = copy.deepcopy(fc2s)
    
    model = temp_model.to(device).eval()
    full_model = full_model.to(device).eval()
    
    hook_inputs_full_model = {}
    hook_outputs_full_model = {}

    hooks_full_model = []
    recon_list = [0 for _ in range(4 * 24 if args.model == "swin_small" or args.model == "swin_base" else 4 * 12)]
    
    def register_hooks(model, hook_inputs, hook_outputs, layer_name):
        def hook(module, input, output):
            hook_inputs[layer_name] = input[0].detach().cpu().numpy()
            hook_outputs[layer_name] = output.detach().cpu().numpy()
        return hook

    for name, module in full_model.named_modules():
        if isinstance(module, nn.Linear) and 'blocks' in name:
            hooks_full_model.append(module.register_forward_hook(register_hooks(full_model, hook_inputs_full_model, hook_outputs_full_model, name)))
    
    with torch.no_grad():
        for input_data, target in calib_loader:
            input_data, target = input_data.to(device), target.to(device)
            full_model(input_data)

    i = 0
    for layer_name in hook_outputs_full_model:
        input_full_model = hook_inputs_full_model[layer_name]
        output_full_model = hook_outputs_full_model[layer_name]
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and layer_name in name:
                output_model = module(torch.from_numpy(input_full_model).to(device)).detach().cpu().numpy()
                
        if output_model.shape != output_full_model.shape:
            output_model = np.squeeze(output_model)
            output_full_model = np.squeeze(output_full_model)
        if len(output_model.shape) > 2:
            output_model = output_model.reshape(output_model.shape[0], -1)
            output_full_model = output_full_model.reshape(output_full_model.shape[0], -1)
                
        recon_error = np.linalg.norm(output_full_model - output_model, ord='fro') ** 2 / np.linalg.norm(output_full_model, ord="fro") ** 2
        # recon_error = np.linalg.norm(output_full_model - output_model, ord='fro') ** 2

        recon_list[i] += recon_error
        i += 1
  
    recon_qkv, recon_proj, recon_fc1, recon_fc2 = scaling(args, recon_list)

    recon_list = []
    for qkv, proj, fc1, fc2 in zip(recon_qkv, recon_proj, recon_fc1, recon_fc2):
        recon_list.append(qkv)
        recon_list.append(proj)
        recon_list.append(fc1)
        recon_list.append(fc2)
        
    bit_list = []
    for qkv, proj, fc1, fc2 in zip(qkvs, projs, fc1s, fc2s):
        bit_list.append(qkv)
        bit_list.append(proj)
        bit_list.append(fc1)
        bit_list.append(fc2)
    
    recon_dec_list = []
    recon_inc_list = []
    gaussian_adj_ratio = [82.74, 6.59, 4.70, 4.29, 4.13, 4.12, 4.03]
    
    for i in range(len(recon_list)):
        cur_bit = bit_list[i]
        if cur_bit > 1:
            recon_dec_list.append(recon_list[i] * ((gaussian_adj_ratio[cur_bit-2]) -  1))
        else:
            recon_dec_list.append(99999999)
        if cur_bit < 8:
            recon_inc_list.append(recon_list[i] * (1 - (1 / gaussian_adj_ratio[cur_bit-1])))
        else:
            recon_inc_list.append(0)
                
    for idx in range(4):
        print(f"Delta recon error - decreasing 1 bit:")
        print([f"{recon_dec_list[i]:.3f}" for i in range(len(recon_list)) if i % 4 == idx])
        print(f"Delta recon error - increasing 1 bit:")
        print([f"{recon_inc_list[i]:.3f}" for i in range(len(recon_list)) if i % 4 == idx])
        
    sorted_dec_list = sorted(recon_dec_list)
    sorted_inc_list = sorted(recon_inc_list)
    
    def num_weight(idx):
        if idx % 4 == 0:
            return 3
        elif idx % 4 == 1:
            return 1
        else:
            return 4

    maxs = []
    mins = []

    max_item = sorted_inc_list.pop(len(sorted_inc_list) - len(maxs) - 1)
    maxs.append(max_item)
    bit_decreases = sum([num_weight(recon_dec_list.index(value)) for value in mins])
    bit_increases = sum([num_weight(recon_inc_list.index(value)) for value in maxs])
            
    print(f"Current Margin: {args.margin}")
    while bit_increases + args.margin > bit_decreases:
        min_item = sorted_dec_list.pop(0)
        if bit_list[recon_dec_list.index(min_item)] > 1:
            mins.append(min_item)
        bit_decreases = sum([num_weight(recon_dec_list.index(value)) for value in mins])
        bit_increases = sum([num_weight(recon_inc_list.index(value)) for value in maxs])

    args.margin = bit_increases + args.margin - bit_decreases
    print(f"Updated Margin: {args.margin}")

    if sum(maxs) > sum(mins):
        print("Update bits")
        print(f"Maxs: {maxs}, indices: {[recon_inc_list.index(value) for value in maxs]}")
        print(f"Mins: {mins}, indices: {[recon_dec_list.index(value) for value in mins]}")
        for idx in [recon_dec_list.index(value) for value in mins]:
            if idx % 4 == 0:
                new_qkvs[idx // 4] -=  1
            elif idx % 4 == 1:
                new_projs[idx // 4] -= 1
            elif idx % 4 == 2:
                new_fc1s[idx // 4] -= 1
            else:
                new_fc2s[idx // 4] -= 1
        for idx in [recon_inc_list.index(value) for value in maxs]:
            if idx % 4 == 0:
                new_qkvs[idx // 4] += 1
            elif idx % 4 == 1:
                new_projs[idx // 4] += 1
            elif idx % 4 == 2:
                new_fc1s[idx // 4] += 1
            else:
                new_fc2s[idx // 4] += 1
    
    return new_qkvs, new_projs, new_fc1s, new_fc2s


def main(args):
    logging.info("{} - start the process.".format(get_cur_time()))
    logging.info(str(args))
    dir_path = os.path.dirname(os.path.abspath(args.config))
    if dir_path not in sys.path:
        sys.path.append(dir_path)
    module_name = os.path.splitext(os.path.basename(args.config))[0]
    imported_module = importlib.import_module(module_name)
    Config = getattr(imported_module, 'Config')
    logging.info("Successfully imported Config class!")
        
    cfg = Config()
    cfg.calib_size = args.calib_size if hasattr(args, 'calib_size') else cfg.calib_size
    cfg.calib_batch_size = args.calib_batch_size if hasattr(args, 'calib_batch_size') else cfg.calib_batch_size
    cfg.w_bit = args.w_bit if hasattr(args, 'w_bit') else cfg.w_bit
    cfg.a_bit = args.a_bit if hasattr(args, 'a_bit') else cfg.a_bit
    cfg.s_bit = args.s_bit if hasattr(args, 's_bit') else cfg.s_bit
    for name, value in vars(cfg).items():
        logging.info(f"{name}: {value}")
        
    if args.device.startswith('cuda:'):
        gpu_id = args.device.split(':')[1]
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
        args.device = 'cuda:0'
    args.margin = 0
    device = torch.device(args.device)
    
    model_zoo = {
        'vit_tiny'  : 'vit_tiny_patch16_224',
        'vit_small' : 'vit_small_patch16_224',
        'vit_base'  : 'vit_base_patch16_224',
        'vit_large' : 'vit_large_patch16_224',

        'deit_tiny' : 'deit_tiny_patch16_224',
        'deit_small': 'deit_small_patch16_224',
        'deit_base' : 'deit_base_patch16_224',

        'swin_tiny' : 'swin_tiny_patch4_window7_224',
        'swin_small': 'swin_small_patch4_window7_224',
        'swin_base' : 'swin_base_patch4_window7_224',
        'swin_base_384': 'swin_base_patch4_window12_384',
    }

    seed_all(args.seed)
    
    logging.info('Building model ...')
    try:
        model = timm.create_model(model_zoo[args.model], checkpoint_path='./checkpoints/vit_raw/{}.bin'.format(model_zoo[args.model]))
    except:
        model = timm.create_model(model_zoo[args.model], pretrained=True)
        
    model = assign_block_idx(model, args.model)
    full_model = copy.deepcopy(model)
    full_model.to(device)
    full_model.eval()
    model.to(device)
    model.eval()
    data_path = args.dataset
    g = mydatasets.ViTImageNetLoaderGenerator(data_path, args.val_batch_size, args.num_workers, kwargs={"model":model})
    
    logging.info('Building validation dataloader ...')
    val_loader = g.val_loader()
    criterion = nn.CrossEntropyLoss().to(device)

    reparam = args.load_calibrate_checkpoint is None
    logging.info('Wraping quantiztion modules (reparam: {}) ...'.format(reparam))

    qkvs, projs, fc1s, fc2s = load_bits_from_ilp(args)
    
    print(f"QKVs: {qkvs}")
    print(f"Projs: {projs}")
    print(f"FC1s: {fc1s}")
    print(f"FC2s: {fc2s}")
    
    _, model = wrap_modules_layer_wise(model, cfg, qkvs, projs, fc1s, fc2s, reparam=reparam)
    model.to(device)
    model.eval()
    
    logging.info("{} - start calibration".format(get_cur_time()))
    calib_loader = g.calib_loader(num=cfg.calib_size, batch_size=cfg.calib_batch_size, seed=args.seed)
    quant_calibrator = QuantCalibrator(model, calib_loader)
    quant_calibrator.batching_quant_calib()
    model = wrap_reparamed_modules_in_net(model)
    model.to(device)
    logging.info("{} - calibration finished.".format(get_cur_time()))
    
    temp_model = copy.deepcopy(model)
    finish_training(temp_model)
    logging.info('Validating after calibration ...')
    val_loss, val_prec1, val_prec5 = validate(val_loader, temp_model, criterion, print_freq=args.print_freq, device=device)
    
    for iter in range(args.iter):
        logging.info("-" * 50)
        logging.info(f">>>>> Iteration {iter+1} / {args.iter}")
        logging.info("-" * 50)
        
        new_qkvs, new_projs, new_fc1s, new_fc2s = update_bits(args, calib_loader, model, full_model, qkvs, projs, fc1s, fc2s, device)
        
        if new_qkvs == qkvs and new_projs == projs and new_fc1s == fc1s and new_fc2s == fc2s:
            logging.info("Break update.")
            break
        else:
            print("Before:")
            print(qkvs)
            print(projs)
            print(fc1s)
            print(fc2s)
            qkvs = new_qkvs
            projs = new_projs
            fc1s = new_fc1s
            fc2s = new_fc2s
            print("="*50)
            print("After:")
            print(qkvs)
            print(projs)
            print(fc1s)
            print(fc2s)
        
        update_model = copy.deepcopy(full_model)
        
        _, update_model = wrap_modules_layer_wise(update_model, cfg, qkvs, projs, fc1s, fc2s, reparam=reparam)
        update_model.to(device)
        update_model.eval()
        
        logging.info(f"{get_cur_time()} [Iteration {iter+1}] - start calibration.")
        quant_calibrator = QuantCalibrator(update_model, calib_loader)
        quant_calibrator.batching_quant_calib()
        update_model = wrap_reparamed_modules_in_net(update_model)
        update_model.to(device)
        logging.info(f"{get_cur_time()} [Iteration {iter+1}] - calibration finished.")

        finish_training(update_model)
        logging.info(f'[Iteration {iter+1} - Validating after calibration ...')
        validate(val_loader, update_model, criterion, print_freq=args.print_freq, device=device)
        
        temp_model = update_model
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
    
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import os
import random

def load_bits_from_ilp(args):
    data = {}
    file_path = get_bits_path_from_args(args)
        
    print(f"Load bits from path: {file_path}")
    with open(file_path, "r") as file:
        for line in file:
            key, values = line.strip().split(" = ")
            data[key] = list(map(int, values.strip("[]").split(", ")))

    qkvs = data["qkvs"]
    projs = data["projs"]
    fc1s = data["fc1s"]
    fc2s = data["fc2s"]

    return qkvs, projs, fc1s, fc2s

FP_ACCS = {
    'vit_small' : 81.38,
    'vit_base'  : 84.53,
    
    'deit_tiny' : 72.13,
    'deit_small': 79.83,
    'deit_base' : 81.80,

    'swin_small': 83.23,
    'swin_base' : 85.27,
}

def load_acc_drops(args):    
    file_path = f"values/acc_drops_{args.model}.txt"
    with open(file_path, "r") as file:
        for line in file:
            key, values = line.strip().split(" = ")
            acc_1bit = list(map(float, values.strip("[]").split(",")))
    
    acc_drops = FP_ACCS[args.model] - np.array(acc_1bit)

    return acc_drops

def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    
def scaling(args, input):
    acc_drop_1bit = load_acc_drops(args)
    
    if len(input) == 4:
        recon_qkv, recon_proj, recon_fc1, recon_fc2 = input
    else:
        recon_qkv, recon_proj, recon_fc1, recon_fc2 = [], [], [], []

        for i, recon in enumerate(input):
            if i % 4 == 0:    
                recon_qkv.append(recon)
            elif i % 4 == 1:
                recon_proj.append(recon)
            elif i % 4 == 2:
                recon_fc1.append(recon)
            elif i % 4 == 3:
                recon_fc2.append(recon)
                
    drop_qkv, drop_proj, drop_fc1, drop_fc2 = [], [], [], []
    for i, drop in enumerate(acc_drop_1bit):
        if i % 4 == 0:
            drop_qkv.append(drop)            
        elif i % 4 == 1:
            drop_proj.append(drop)
        elif i % 4 == 2:
            drop_fc1.append(drop)
        elif i % 4 == 3:
            drop_fc2.append(drop)

    if getattr(args, "no_scale", False):
        qkv_scale, proj_scale, fc1_scale, fc2_scale = 1, 1, 1, 1
    else:
        qkv_scale = np.array(recon_qkv).mean() / np.array(drop_qkv).mean()
        proj_scale = np.array(recon_proj).mean() / np.array(drop_proj).mean()
        fc1_scale = np.array(recon_fc1).mean() / np.array(drop_fc1).mean()
        fc2_scale = np.array(recon_fc2).mean() / np.array(drop_fc2).mean()

    recon_qkv = np.array(recon_qkv) / qkv_scale
    recon_proj = np.array(recon_proj) / proj_scale
    recon_fc1 = np.array(recon_fc1) / fc1_scale
    recon_fc2 = np.array(recon_fc2) / fc2_scale
    
    print(f"Scales: {qkv_scale:.3f}, {proj_scale:.3f}, {fc1_scale:.3f}, {fc2_scale:.3f}")
    
    return recon_qkv, recon_proj, recon_fc1, recon_fc2

def get_bits_path_from_args(args):
    file_path = "values/" + args.model + "_" + str(args.bit) + ".txt"
    return file_path
import torch
from torch import nn
from quant_layers.linear import *
from quant_layers.matmul import *
from quant_layers.conv import *
from functools import partial
import timm
from timm.models.vision_transformer import Attention
from timm.models.swin_transformer import WindowAttention
from types import MethodType
from tqdm import tqdm


class MatMul(nn.Module):
    def forward(self, A, B):
        return A @ B


def vit_attn_forward(self, x):
    B, N, C = x.shape
    x = self.qkv(x)
    qkv = x.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = (qkv[0], qkv[1], qkv[2])
    q, k = self.q_norm(q), self.k_norm(k)
    attn = self.matmul1(q, k.transpose(-2, -1)) * self.scale
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)
    x = self.matmul2(attn, v)
    x = x.transpose(1, 2).reshape(B, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def swin_attn_forward(self, x, mask=None):
    B_, N, C = x.shape
    x = self.qkv(x)
    qkv = x.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q = q * self.scale
    attn = self.matmul1(q, k.transpose(-2, -1))
    attn = attn + self._get_rel_pos_bias()
    if mask is not None:
        nW = mask.shape[0]
        attn = attn.view(-1, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
        attn = attn.view(-1, self.num_heads, N, N)
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)
    x = self.matmul2(attn, v).transpose(1, 2).reshape(B_, N, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x

def wrap_modules_in_net(model, cfg, reparam=False):
    for name, module in model.named_modules():
        if isinstance(module, Attention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.forward = MethodType(vit_attn_forward, module)
        if isinstance(module, WindowAttention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.forward = MethodType(swin_attn_forward, module)

    module_dict={}
    for name, module in model.named_modules():
        module_dict[name] = module
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            raise RuntimeError(f"father module {father_name} not found")

        if isinstance(module, nn.Conv2d):
            idx = idx + 1 if idx != 0 else idx
            new_module = AsymmetricallyBatchingQuantConv2d(
                in_channels = module.in_channels, 
                out_channels = module.out_channels,
                kernel_size = module.kernel_size,
                stride = module.stride,
                mode = 'raw',
                w_bit = cfg.w_bit,
                a_bit = cfg.qconv_a_bit,
                calib_batch_size = cfg.calib_batch_size,
                search_round = cfg.search_round,
                eq_n = cfg.eq_n,
                fpcs = cfg.fpcs,
                steps = cfg.steps,
            )
            new_module.weight.data.copy_(module.weight.data)
            new_module.bias.data.copy_(module.bias.data)
            setattr(father_module, name[idx:], new_module)
        if isinstance(module, MatMul):
            idx = idx + 1 if idx != 0 else idx
            matmul_kwargs = {
                'B_bit': cfg.a_bit,
                'mode': 'raw',
                'calib_batch_size': cfg.calib_batch_size,
                'search_round': cfg.search_round,
                'eq_n': cfg.eq_n,
                'head_channel_wise': cfg.matmul_head_channel_wise,
                'num_heads': father_module.num_heads,
                'fpcs': cfg.fpcs,
                'steps': cfg.steps,
            }
            if 'matmul2' in name:
                new_module = PostSoftmaxAsymmetricallyBatchingQuantMatMul(
                    A_bit = cfg.s_bit,
                    **matmul_kwargs,
                    quantizer = cfg.post_softmax_quantizer,
                )
            else:
                new_module = AsymmetricallyBatchingQuantMatMul(
                    A_bit = cfg.a_bit,
                    **matmul_kwargs
                )
            setattr(father_module, name[idx:], new_module)
        if isinstance(module, nn.Linear):
            cur_a_bit = cfg.qhead_a_bit if 'head' in name else cfg.a_bit
            linear_kwargs = {
                'in_features': module.in_features,
                'out_features': module.out_features,
                'bias': module.bias is not None,
                'mode': 'raw',
                'w_bit': cfg.w_bit,
                'a_bit': cur_a_bit,
                'calib_batch_size': cfg.calib_batch_size,
                'search_round': cfg.search_round,
                'eq_n': cfg.eq_n,
                'n_V': 3 if 'qkv' in name else 1,
                'fpcs': cfg.fpcs,
                'steps': cfg.steps,
            }
            idx = idx + 1 if idx != 0 else idx
            if cur_a_bit == cfg.w_bit and reparam and ('qkv' in name or 'reduction' in name or 'fc1' in name):
                idxx = father_name.rfind('.')
                idxx = 0 if idxx == -1 else idxx
                grandfather_name = father_name[:idxx]
                if grandfather_name in module_dict:
                    grandfather_module = module_dict[grandfather_name]
                new_module = AsymmetricallyChannelWiseBatchingQuantLinear(
                    **linear_kwargs, 
                )
                if 'qkv' in name:
                    new_module.prev_layer = grandfather_module.norm1
                if 'fc1' in name:
                    new_module.prev_layer = grandfather_module.norm2
                if 'reduction' in name:
                    new_module.prev_layer = father_module.norm
            elif 'fc2' in name and cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2', 'ptq4vit']:
                if cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2']:
                    new_module = PostGeluLogBasedBatchingQuantLinear(
                        **linear_kwargs,
                        quantizer = cfg.post_gelu_quantizer,
                    )
                elif cfg.post_gelu_quantizer == 'ptq4vit':
                    new_module = PostGeluTwinUniformBatchingQuantLinear(
                        **linear_kwargs,
                    )
            else: 
                new_module = AsymmetricallyBatchingQuantLinear(
                    **linear_kwargs,
                )
            new_module.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                new_module.bias.data.copy_(module.bias.data)
            setattr(father_module, name[idx:], new_module)
    return model
    
    
def wrap_components_in_net(model, cfg, reparam=False):
    for name, module in model.named_modules():
        if isinstance(module, Attention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.forward = MethodType(vit_attn_forward, module)
        if isinstance(module, WindowAttention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.forward = MethodType(swin_attn_forward, module)

    module_dict={}
    for name, module in model.named_modules():
        module_dict[name] = module
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            raise RuntimeError(f"father module {father_name} not found")

        if isinstance(module, nn.Conv2d):
            idx = idx + 1 if idx != 0 else idx
            new_module = AsymmetricallyBatchingQuantConv2d(
                in_channels = module.in_channels, 
                out_channels = module.out_channels,
                kernel_size = module.kernel_size,
                stride = module.stride,
                mode = 'raw',
                w_bit = cfg.w_bit,
                a_bit = cfg.qconv_a_bit,
                calib_batch_size = cfg.calib_batch_size,
                search_round = cfg.search_round,
                eq_n = cfg.eq_n,
                fpcs = cfg.fpcs,
                steps = cfg.steps,
            )
            new_module.weight.data.copy_(module.weight.data)
            new_module.bias.data.copy_(module.bias.data)
            setattr(father_module, name[idx:], new_module)
        if isinstance(module, MatMul):
            idx = idx + 1 if idx != 0 else idx
            matmul_kwargs = {
                'B_bit': cfg.a_bit,
                'mode': 'raw',
                'calib_batch_size': cfg.calib_batch_size,
                'search_round': cfg.search_round,
                'eq_n': cfg.eq_n,
                'head_channel_wise': cfg.matmul_head_channel_wise,
                'num_heads': father_module.num_heads,
                'fpcs': cfg.fpcs,
                'steps': cfg.steps,
            }
            if 'matmul2' in name:
                new_module = PostSoftmaxAsymmetricallyBatchingQuantMatMul(
                    A_bit = cfg.s_bit,
                    **matmul_kwargs,
                    quantizer = cfg.post_softmax_quantizer,
                )
            else:
                new_module = AsymmetricallyBatchingQuantMatMul(
                    A_bit = cfg.a_bit,
                    **matmul_kwargs
                )
            setattr(father_module, name[idx:], new_module)
        if isinstance(module, nn.Linear):
            cur_a_bit = cfg.qhead_a_bit if 'head' in name else cfg.a_bit
            linear_kwargs = {
                'in_features': module.in_features,
                'out_features': module.out_features,
                'bias': module.bias is not None,
                'mode': 'raw',
                'w_bit': cfg.w_bit,
                'a_bit': cur_a_bit,
                'calib_batch_size': cfg.calib_batch_size,
                'search_round': cfg.search_round,
                'eq_n': cfg.eq_n,
                'n_V': 3 if 'qkv' in name else 1,
                'fpcs': cfg.fpcs,
                'steps': cfg.steps,
            }
            idx = idx + 1 if idx != 0 else idx
            if cur_a_bit == cfg.w_bit and reparam and ('qkv' in name or 'reduction' in name or 'fc1' in name):
                idxx = father_name.rfind('.')
                idxx = 0 if idxx == -1 else idxx
                grandfather_name = father_name[:idxx]
                if grandfather_name in module_dict:
                    grandfather_module = module_dict[grandfather_name]
                new_module = AsymmetricallyChannelWiseBatchingQuantLinear(
                    **linear_kwargs, 
                )
                if 'qkv' in name:
                    new_module.prev_layer = grandfather_module.norm1
                if 'fc1' in name:
                    new_module.prev_layer = grandfather_module.norm2
                if 'reduction' in name:
                    new_module.prev_layer = father_module.norm
            elif 'fc2' in name and cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2', 'ptq4vit']:
                if cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2']:
                    new_module = PostGeluLogBasedBatchingQuantLinear(
                        **linear_kwargs,
                        quantizer = cfg.post_gelu_quantizer,
                    )
                elif cfg.post_gelu_quantizer == 'ptq4vit':
                    new_module = PostGeluTwinUniformBatchingQuantLinear(
                        **linear_kwargs,
                    )
            else: 
                new_module = AsymmetricallyBatchingQuantLinear(
                    **linear_kwargs,
                )
            new_module.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                new_module.bias.data.copy_(module.bias.data)
            setattr(father_module, name[idx:], new_module)
    return model

def wrap_modules_layer_wise(model, cfg, bit_list, projs, fc1s, fc2s, reparam=False):
    module_dict={}
    max_block_idx = -1
    total_bits = 0  
    total_params = 0
    
    for name, module in model.named_modules():
        module_dict[name] = module
        if isinstance(module, Attention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.matmul1.block_idx = module.block_idx
            module.matmul2.block_idx = module.block_idx
            module.forward = MethodType(vit_attn_forward, module)
        if isinstance(module, WindowAttention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.matmul1.block_idx = module.block_idx
            module.matmul2.block_idx = module.block_idx
            module.forward = MethodType(swin_attn_forward, module)
        if not module.block_idx is None:
            max_block_idx = max(max_block_idx, module.block_idx)
    
    assert(len(bit_list) == max_block_idx + 1)
    # print(f"max_block_idx: {max_block_idx}")

    for name, module in model.named_modules():
        # print(name)
        if module.block_idx is not None:
            qkv_bit = bit_list[module.block_idx]
            proj_bit = projs[module.block_idx]
            fc1_bit = fc1s[module.block_idx]
            fc2_bit = fc2s[module.block_idx]
            layer_bit = 0
            idx = name.rfind('.')
            if idx == -1:
                idx = 0
            father_name = name[:idx]
            if father_name in module_dict:
                father_module = module_dict[father_name]
            else:
                raise RuntimeError(f"father module {father_name} not found")
            
            num_params = sum(p.numel() for p in module.parameters())

            if isinstance(module, nn.Conv2d):
                if qkv_bit == 32: 
                    continue
                if not hasattr(module, 'prev_bits'):
                    module.prev_bits = 32
                if module.prev_bits == qkv_bit:
                    continue
                idx = idx + 1 if idx != 0 else idx
                new_module = AsymmetricallyBatchingQuantConv2d(
                    in_channels = module.in_channels, 
                    out_channels = module.out_channels,
                    kernel_size = module.kernel_size,
                    stride = module.stride,
                    mode = 'raw',
                    w_bit = qkv_bit,
                    a_bit = cfg.qconv_a_bit,
                    calib_batch_size = cfg.calib_batch_size,
                    search_round = cfg.search_round,
                    eq_n = cfg.eq_n,
                    fpcs = cfg.fpcs,
                    steps = cfg.steps,
                )
                new_module.weight.data.copy_(module.weight.data)
                new_module.bias.data.copy_(module.bias.data)
                setattr(father_module, name[idx:], new_module)
                layer_bit = qkv_bit
            if isinstance(module, MatMul):
                if qkv_bit == 32: 
                    continue
                if not hasattr(module, 'prev_bits'):
                    module.prev_bits = 32
                if module.prev_bits == qkv_bit:
                    continue
                idx = idx + 1 if idx != 0 else idx
                matmul_kwargs = {
                    'B_bit': qkv_bit,
                    'mode': 'raw',
                    'calib_batch_size': cfg.calib_batch_size,
                    'search_round': cfg.search_round,
                    'eq_n': cfg.eq_n,
                    'head_channel_wise': cfg.matmul_head_channel_wise,
                    'num_heads': father_module.num_heads,
                    'fpcs': cfg.fpcs,
                    'steps': cfg.steps,
                }
                if 'matmul2' in name:
                    new_module = PostSoftmaxAsymmetricallyBatchingQuantMatMul(
                        A_bit = qkv_bit,
                        **matmul_kwargs,
                        quantizer = cfg.post_softmax_quantizer,
                    )
                else:
                    new_module = AsymmetricallyBatchingQuantMatMul(
                        A_bit = qkv_bit,
                        **matmul_kwargs
                    )
                setattr(father_module, name[idx:], new_module)
                layer_bit = qkv_bit
            if isinstance(module, nn.Linear):
                linear_bits = proj_bit if 'proj' in name else fc2_bit if 'fc2' in name else qkv_bit if 'qkv' in name else fc1_bit if 'fc1' in name else 8
                if linear_bits == 32: 
                    total_bits += num_params * linear_bits 
                    total_params += num_params
                    continue
                if not hasattr(module, 'prev_bits'):
                    module.prev_bits = 32
                if module.prev_bits == linear_bits:
                    total_bits += num_params * linear_bits 
                    total_params += num_params
                    continue
                module.prev_bits = linear_bits
                cur_a_bits = cfg.qhead_a_bit if 'head' in name else linear_bits
                if linear_bits == 0: raise RuntimeError(f"[linear_bits: {linear_bits}] linear layer {name} not found")
                layer_bit = linear_bits
                linear_kwargs = {
                    'in_features': module.in_features,
                    'out_features': module.out_features,
                    'bias': module.bias is not None,
                    'mode': 'raw',
                    'w_bit': linear_bits,
                    'a_bit': cur_a_bits,
                    'calib_batch_size': cfg.calib_batch_size,
                    'search_round': cfg.search_round,
                    'eq_n': cfg.eq_n,
                    'n_V': 3 if 'qkv' in name else 1,
                    'fpcs': cfg.fpcs,
                    'steps': cfg.steps,
                }
                idx = idx + 1 if idx != 0 else idx
                if cur_a_bits == linear_bits and reparam and ('qkv' in name or 'reduction' in name or 'fc1' in name):
                    idxx = father_name.rfind('.')
                    idxx = 0 if idxx == -1 else idxx
                    grandfather_name = father_name[:idxx]
                    if grandfather_name in module_dict:
                        grandfather_module = module_dict[grandfather_name]
                    new_module = AsymmetricallyChannelWiseBatchingQuantLinear(
                        **linear_kwargs, 
                    )
                    if 'qkv' in name:
                        new_module.prev_layer = grandfather_module.norm1
                    if 'fc1' in name:
                        new_module.prev_layer = grandfather_module.norm2
                    if 'reduction' in name:
                        new_module.prev_layer = father_module.norm
                elif 'fc2' in name and cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2', 'ptq4vit']:
                    if cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2']:
                        new_module = PostGeluLogBasedBatchingQuantLinear(
                            **linear_kwargs,
                            quantizer = cfg.post_gelu_quantizer,
                        )
                    elif cfg.post_gelu_quantizer == 'ptq4vit':
                        new_module = PostGeluTwinUniformBatchingQuantLinear(
                            **linear_kwargs,
                        )
                else: 
                    new_module = AsymmetricallyBatchingQuantLinear(
                        **linear_kwargs,
                    )
                new_module.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    new_module.bias.data.copy_(module.bias.data)
                setattr(father_module, name[idx:], new_module)
                # print(f"{name} bit: {layer_bit}")
                total_bits += num_params * layer_bit 
                total_params += num_params
            # print(f"{name} bit: {layer_bit}")
        else:
            # print(f"skip layer: {name}")
            pass
            # raise RuntimeError(f"block_idx not found in {name}")
    avg_bit_count = total_bits / total_params if total_params > 0 else 0
    return avg_bit_count, model


def wrap_reparamed_modules_in_net(model):
    module_dict={}
    for name, module in model.named_modules():
        module_dict[name] = module
        idx = name.rfind('.')
        if idx == -1:
            idx = 0
        father_name = name[:idx]
        if father_name in module_dict:
            father_module = module_dict[father_name]
        else:
            raise RuntimeError(f"father module {father_name} not found")

        if isinstance(module, AsymmetricallyChannelWiseBatchingQuantLinear):
            idx = idx + 1 if idx != 0 else idx
            linear_kwargs = {
                'in_features': module.in_features,
                'out_features': module.out_features,
                'bias': module.bias is not None,
                'mode': module.mode,
                'w_bit': module.w_quantizer.n_bits,
                'a_bit': module.a_quantizer.n_bits,
                'calib_batch_size': module.calib_batch_size,
                'search_round': module.search_round,
                'eq_n': module.eq_n,
                'n_V': module.n_V,
                'fpcs': module.fpcs,
                'steps': module.steps,
            }
            new_module = AsymmetricallyBatchingQuantLinear(**linear_kwargs)
            new_module.load_state_dict(module.state_dict())
            new_module.calibrated = True
            new_module.a_quantizer.inited = True
            new_module.w_quantizer.inited = True
            setattr(father_module, name[idx:], new_module)
    return model

def assign_block_idx(model, model_name):
    layer_count = -1
    if model_name.startswith('vit') or model_name.startswith('deit'):
        for name, module in model.named_modules():
            if 'blocks.' in name:
                parts = name.split('.')
                block_idx = parts.index('blocks') + 1
                block_idx = int(parts[block_idx])
                layer_count = max(layer_count, block_idx)
            else:
                block_idx = None
            module.block_idx = block_idx
    elif model_name.startswith('swin'):
        layer_map = {}
        for name, module in model.named_modules():
            if 'layers.' in name and 'blocks.' in name:
                parts = name.split('.')
                a = int(parts[parts.index('layers') + 1])
                b = int(parts[parts.index('blocks') + 1])
                unique_key = (a, b)
                if unique_key not in layer_map:
                    layer_count += 1
                    layer_map[unique_key] = layer_count
                module.block_idx = layer_map[unique_key]
            else:
                module.block_idx = None
    else:
        raise NotImplementedError(f"model {model_name} not supported")
        
    print(f"Total number of layers: {layer_count+1}")
    return model

def wrap_a_module_else_4bit_in_net(model, cfg, block_idx, module_type, reparam=False):
    module_dict={}
    for name, module in model.named_modules():
        module_dict[name] = module
        if isinstance(module, Attention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.matmul1.block_idx = module.block_idx
            module.matmul2.block_idx = module.block_idx
            module.forward = MethodType(vit_attn_forward, module)
        if isinstance(module, WindowAttention):
            setattr(module, "matmul1", MatMul())
            setattr(module, "matmul2", MatMul())
            module.matmul1.block_idx = module.block_idx
            module.matmul2.block_idx = module.block_idx
            module.forward = MethodType(swin_attn_forward, module)

    for name, module in model.named_modules():
        # print(name, module.block_idx)
        if module.block_idx == block_idx and module_type in name:
            print(name, module.block_idx)
            idx = name.rfind('.')
            if idx == -1:
                idx = 0
            father_name = name[:idx]
            if father_name in module_dict:
                father_module = module_dict[father_name]
            else:
                raise RuntimeError(f"father module {father_name} not found")

            if isinstance(module, nn.Conv2d):
                idx = idx + 1 if idx != 0 else idx
                new_module = AsymmetricallyBatchingQuantConv2d(
                    in_channels = module.in_channels, 
                    out_channels = module.out_channels,
                    kernel_size = module.kernel_size,
                    stride = module.stride,
                    mode = 'raw',
                    w_bit = cfg.w_bit,
                    a_bit = cfg.qconv_a_bit,
                    calib_batch_size = cfg.calib_batch_size,
                    search_round = cfg.search_round,
                    eq_n = cfg.eq_n,
                    fpcs = cfg.fpcs,
                    steps = cfg.steps,
                )
                new_module.weight.data.copy_(module.weight.data)
                new_module.bias.data.copy_(module.bias.data)
                setattr(father_module, name[idx:], new_module)
            if isinstance(module, MatMul):
                idx = idx + 1 if idx != 0 else idx
                matmul_kwargs = {
                    'B_bit': cfg.a_bit,
                    'mode': 'raw',
                    'calib_batch_size': cfg.calib_batch_size,
                    'search_round': cfg.search_round,
                    'eq_n': cfg.eq_n,
                    'head_channel_wise': cfg.matmul_head_channel_wise,
                    'num_heads': father_module.num_heads,
                    'fpcs': cfg.fpcs,
                    'steps': cfg.steps,
                }
                if 'matmul2' in name:
                    new_module = PostSoftmaxAsymmetricallyBatchingQuantMatMul(
                        A_bit = cfg.s_bit,
                        **matmul_kwargs,
                        quantizer = cfg.post_softmax_quantizer,
                    )
                else:
                    new_module = AsymmetricallyBatchingQuantMatMul(
                        A_bit = cfg.a_bit,
                        **matmul_kwargs
                    )
                setattr(father_module, name[idx:], new_module)
            if isinstance(module, nn.Linear):
                cur_a_bit = cfg.qhead_a_bit if 'head' in name else cfg.a_bit
                linear_kwargs = {
                    'in_features': module.in_features,
                    'out_features': module.out_features,
                    'bias': module.bias is not None,
                    'mode': 'raw',
                    'w_bit': cfg.w_bit,
                    'a_bit': cur_a_bit,
                    'calib_batch_size': cfg.calib_batch_size,
                    'search_round': cfg.search_round,
                    'eq_n': cfg.eq_n,
                    'n_V': 3 if 'qkv' in name else 1,
                    'fpcs': cfg.fpcs,
                    'steps': cfg.steps,
                }
                idx = idx + 1 if idx != 0 else idx
                if cur_a_bit == cfg.w_bit and reparam and ('qkv' in name or 'reduction' in name or 'fc1' in name):
                    idxx = father_name.rfind('.')
                    idxx = 0 if idxx == -1 else idxx
                    grandfather_name = father_name[:idxx]
                    if grandfather_name in module_dict:
                        grandfather_module = module_dict[grandfather_name]
                    new_module = AsymmetricallyChannelWiseBatchingQuantLinear(
                        **linear_kwargs, 
                    )
                    if 'qkv' in name:
                        new_module.prev_layer = grandfather_module.norm1
                    if 'fc1' in name:
                        new_module.prev_layer = grandfather_module.norm2
                    if 'reduction' in name:
                        new_module.prev_layer = father_module.norm
                elif 'fc2' in name and cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2', 'ptq4vit']:
                    if cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2']:
                        new_module = PostGeluLogBasedBatchingQuantLinear(
                            **linear_kwargs,
                            quantizer = cfg.post_gelu_quantizer,
                        )
                    elif cfg.post_gelu_quantizer == 'ptq4vit':
                        new_module = PostGeluTwinUniformBatchingQuantLinear(
                            **linear_kwargs,
                        )
                else: 
                    new_module = AsymmetricallyBatchingQuantLinear(
                        **linear_kwargs,
                    )
                new_module.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    new_module.bias.data.copy_(module.bias.data)
                setattr(father_module, name[idx:], new_module)
        else:
            # print(name, module.block_idx)
            idx = name.rfind('.')
            if idx == -1:
                idx = 0
            father_name = name[:idx]
            if father_name in module_dict:
                father_module = module_dict[father_name]
            else:
                raise RuntimeError(f"father module {father_name} not found")

            if isinstance(module, nn.Conv2d):
                idx = idx + 1 if idx != 0 else idx
                new_module = AsymmetricallyBatchingQuantConv2d(
                    in_channels = module.in_channels, 
                    out_channels = module.out_channels,
                    kernel_size = module.kernel_size,
                    stride = module.stride,
                    mode = 'raw',
                    w_bit = 4,
                    a_bit = 8,
                    calib_batch_size = cfg.calib_batch_size,
                    search_round = cfg.search_round,
                    eq_n = cfg.eq_n,
                    fpcs = cfg.fpcs,
                    steps = cfg.steps,
                )
                new_module.weight.data.copy_(module.weight.data)
                new_module.bias.data.copy_(module.bias.data)
                setattr(father_module, name[idx:], new_module)
            if isinstance(module, MatMul):
                idx = idx + 1 if idx != 0 else idx
                matmul_kwargs = {
                    'B_bit': 4,
                    'mode': 'raw',
                    'calib_batch_size': cfg.calib_batch_size,
                    'search_round': cfg.search_round,
                    'eq_n': cfg.eq_n,
                    'head_channel_wise': cfg.matmul_head_channel_wise,
                    'num_heads': father_module.num_heads,
                    'fpcs': cfg.fpcs,
                    'steps': cfg.steps,
                }
                if 'matmul2' in name:
                    new_module = PostSoftmaxAsymmetricallyBatchingQuantMatMul(
                        A_bit = 4,
                        **matmul_kwargs,
                        quantizer = cfg.post_softmax_quantizer,
                    )
                else:
                    new_module = AsymmetricallyBatchingQuantMatMul(
                        A_bit = 4,
                        **matmul_kwargs
                    )
                setattr(father_module, name[idx:], new_module)
            if isinstance(module, nn.Linear):
                cur_a_bit = 4 if 'head' in name else 4
                linear_kwargs = {
                    'in_features': module.in_features,
                    'out_features': module.out_features,
                    'bias': module.bias is not None,
                    'mode': 'raw',
                    'w_bit': 4,
                    'a_bit': cur_a_bit,
                    'calib_batch_size': cfg.calib_batch_size,
                    'search_round': cfg.search_round,
                    'eq_n': cfg.eq_n,
                    'n_V': 3 if 'qkv' in name else 1,
                    'fpcs': cfg.fpcs,
                    'steps': cfg.steps,
                }
                idx = idx + 1 if idx != 0 else idx
                if cur_a_bit == 4 and reparam and ('qkv' in name or 'reduction' in name or 'fc1' in name):
                    idxx = father_name.rfind('.')
                    idxx = 0 if idxx == -1 else idxx
                    grandfather_name = father_name[:idxx]
                    if grandfather_name in module_dict:
                        grandfather_module = module_dict[grandfather_name]
                    new_module = AsymmetricallyChannelWiseBatchingQuantLinear(
                        **linear_kwargs, 
                    )
                    if 'qkv' in name:
                        new_module.prev_layer = grandfather_module.norm1
                    if 'fc1' in name:
                        new_module.prev_layer = grandfather_module.norm2
                    if 'reduction' in name:
                        new_module.prev_layer = father_module.norm
                elif 'fc2' in name and cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2', 'ptq4vit']:
                    if cfg.post_gelu_quantizer in ['adalog', 'log2', 'logsqrt2']:
                        new_module = PostGeluLogBasedBatchingQuantLinear(
                            **linear_kwargs,
                            quantizer = cfg.post_gelu_quantizer,
                        )
                    elif cfg.post_gelu_quantizer == 'ptq4vit':
                        new_module = PostGeluTwinUniformBatchingQuantLinear(
                            **linear_kwargs,
                        )
                else: 
                    new_module = AsymmetricallyBatchingQuantLinear(
                        **linear_kwargs,
                    )
                new_module.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    new_module.bias.data.copy_(module.bias.data)
                setattr(father_module, name[idx:], new_module)
    return model

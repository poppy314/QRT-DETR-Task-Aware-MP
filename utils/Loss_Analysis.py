import torch.nn.functional as F
import torch.nn as nn
from analyse.measure import *

def mse_fuction(x,y): 
    return F.mse_loss(x, y)

def calculate_list_error(list1, list2, type):
    if len(list1) != len(list2):
        raise ValueError("两个列表的长度必须相同")
    if type == 'snr':
        func = torch_snr_error
    if type == 'mse':
        func = torch_mean_square_error
    mse = 0
    count = 0
    for x, y in zip(list1, list2):
        if x == None or y == None:
            count += 1
            continue
        mse += func(x[0], y[0])
    return mse/len(list1)

def calculate_layer_mse(list1, list2):
    if len(list1) != len(list2):
        raise ValueError("两个列表的长度必须相同")
    mse = []
    count = 0
    for x, y in zip(list1, list2):
        if x == None or y == None:
            count += 1
            continue
        result = mse_fuction(x[0], y[0])
        mse.append(result)
    return mse

def nonone_list(modules,fp_list): 
    indices = []
    if len(fp_list) != len(modules):
        raise ValueError("Length of fp_list must match length of modules")
    for i, (module, fp) in enumerate(zip(modules, fp_list)):
        if fp is not None:
            indices.append(i)  
    return indices


def split_list(modules,fp_list):
    conv_indices = []
    linear_indices = []
    if len(fp_list) != len(modules):
        raise ValueError("Length of fp_list must match length of modules")
    for i, (module, fp) in enumerate(zip(modules, fp_list)):
        if isinstance(module.module, nn.Conv2d):
            conv_indices.append(i)  
        elif isinstance(module.module, nn.Linear) and fp is not None:
            linear_indices.append(i)  
    return conv_indices, linear_indices

def total_loss_analyse(fp_modules,fp_list,q_list,type):
    mse = calculate_list_error(fp_list,q_list,type)
    print(f'total mse={mse}')
    fp_conv_list = []
    q_conv_list = []
    fp_linear_list = []
    q_linear_list = []
    index = 0
    for m in fp_modules:
        if isinstance(m.module, nn.Conv2d):
            fp_conv_list.append(fp_list[index])
            q_conv_list.append(q_list[index])
        elif isinstance(m.module, nn.Linear) and fp_list[index] != None:
            fp_linear_list.append(fp_list[index])
            q_linear_list.append(q_list[index])
        index += 1
    mse = calculate_list_error(fp_conv_list, q_conv_list,type)
    print(f'conv mse={mse}')
    mse = calculate_list_error(fp_linear_list, q_linear_list,type)
    print(f'linear mse={mse}')

def layer_analyse(index,fp_list,q_list):
    fps = [fp_list[i] for i in index]
    qs = [q_list[i] for i in index]  
    error = []
    for x, y in zip(fps, qs):
        result = torch_mean_square_error(x[0], y[0])
        #result = torch_snr_error(x[0], y[0])
        error.append(result)
    return error

def calculate_average(list):
    sum = 0
    for x in list:
        sum+=x
    return sum/len(list)


def findindex(modules):
    for i, module in enumerate(modules):
        name =  module.name
        if name.endswith("enc_score_head") :
            print(f'{i}:{name}')
            break
    return i

def spec_analyse(fp_modules,fp_list,q_list,type):
    for m in fp_modules:
        print(m.name)
    error = []
    for i in range(len(fp_list)):
        if fp_list[i] != None:
            result = calculate_list_error([fp_list[i]],[q_list[i]],type)
            error.append(result)
    return error
import os
import glob
import math
import argparse
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

from data import NAB
from trainer import Trainer

parser = argparse.ArgumentParser("Training")

# Dataset
parser.add_argument('--dataset', type=str, default='NAB', help="UCR | NAB")
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--window', type=int, default=512)
parser.add_argument('--stride_train', type=int, default=7)
parser.add_argument('--stride_eval', type=int, default=3)

# Training
parser.add_argument('--max_epoch', type=int, default=300)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--weight_decay', type=float, default=1e-2)
parser.add_argument('--gamma', type=float, default=0.95)

# Model
parser.add_argument('--patch_size', type=int, default=16)
parser.add_argument('--in_chans', type=int, default=1)
parser.add_argument('--embed_dim', type=int, default=128)
parser.add_argument('--num_experts', type=int, default=8)
parser.add_argument('--top_k', type=int, default=1)
parser.add_argument('--encoder_depth', type=int, default=4)
parser.add_argument('--decoder_depth', type=int, default=2)
parser.add_argument('--num_heads', type=int, default=4)
parser.add_argument('--mask_ratio', type=float, default=0.75) # 0.75

# misc
parser.add_argument('--saveroot', type=str, default='../saved')
parser.add_argument('--print_freq', type=int, default=10)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--use-cpu', action='store_true')
parser.add_argument('--save-dir', type=str, default='../log')
parser.add_argument('--eval', action='store_true', help="Eval", default=False)

def get_data_dir(data_type, base_dir="D:/Dev/Data/NAB_test"):
    if data_type == "Train":
        data_dir = glob.glob(f"{os.path.join(base_dir, f'Train_1')}/*.csv*")
    else: data_dir = glob.glob(f"{os.path.join(base_dir, f'{data_type}')}/*.csv*")
    return data_dir

def calculate_steps_per_epoch(total_length, window_size, stride, batch_size, drop_last=False):
    if total_length < window_size:
        return 0
    
    num_segments = ((total_length - window_size) // stride) + 1
    
    if drop_last:
        steps = num_segments // batch_size
    else:
        steps = math.ceil(num_segments / batch_size)
    return steps

def main(options):
    torch.manual_seed(options['seed'])
    os.environ['CUDA_VISIBLE_DEVICES'] = options['gpu']
    use_gpu = torch.cuda.is_available()
    options.update({'use_gpu': use_gpu})
    if options['use_cpu']: use_gpu = False

    if use_gpu:
        print("Currently using GPU: {}".format(options['gpu']))
        cudnn.benchmark = True
        torch.cuda.manual_seed_all(options['seed'])
    else:
        print("Currently using CPU")

    # Dataset
    print(f"{options['dataset']} Preparation")

    if not options["eval"]:
        if 'NAB' in options['dataset']:
            dir_data = get_data_dir("Train")
            trainset = NAB(dir_data, data_type="Train", **options)
        
            steps = calculate_steps_per_epoch(trainset.len_data, options["window"], options["stride_train"], options["batch_size"], drop_last=False)
            options.update({'steps_per_epoch': steps})
            

    if 'NAB' in options['dataset']:
        dir_data = get_data_dir("Eval")
        evalset = NAB(dir_data, data_type="Eval", **options)

    # Model
    model = Trainer(**options)
    print(options)

    if not options["eval"]:
        model.train(trainset, evalset)
    else:
        result = model.eval(evalset)

if __name__ == '__main__':
    args = parser.parse_args()
    options = vars(args)
    
    if not os.path.exists(options['saveroot']):
        os.mkdir(options['saveroot'])

    main(options)
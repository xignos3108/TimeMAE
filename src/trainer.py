import os
import numpy as np
import pandas as pd
import copy
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.TimeMAE import TimeMAE
from models.Score import final_anomaly_score
from utilities import AverageMeter
from plot import plot_eval, plot_sample

class Trainer:
    def __init__(self, **options):
        self.options = options

        self.dir_save = options["saveroot"]
        
        # create model dir
        self.dir_model = os.path.join(self.dir_save, "models")
        if not os.path.exists(self.dir_model):
            os.mkdir(self.dir_model)

        # create result dir
        self.dir_result = os.path.join(self.dir_save, "results")
        if not os.path.exists(self.dir_result):
            os.mkdir(self.dir_result)

        # create sample dir
        self.dir_sample = os.path.join(self.dir_save, "sample")
        if not os.path.exists(self.dir_sample):
            os.mkdir(self.dir_sample)

        self.model = TimeMAE(
            seq_len = options["window"],
            patch_size = options["patch_size"],
            in_chans = options["in_chans"],
            embed_dim = options["embed_dim"],
            encoder_depth = options["encoder_depth"],
            decoder_depth = options["decoder_depth"],
            num_heads = options["num_heads"],
            mask_ratio = options["mask_ratio"]
        )

        self.optimizer = optim.AdamW(self.model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=options["steps_per_epoch"], gamma=options["gamma"])

        if self.options['use_gpu']:
            self.model = self.model.cuda()

    def set_mode(self, mode, mask_ratio=None):
        if mode == "Train":
            self.model.mask_ratio = mask_ratio
            self.model.train()
        else:
            self.model.mask_ratio = 0.0
            self.model.eval()

    def save_models(self, path_ckpt):
        torch.save({
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
        }, path_ckpt)

    def load_models(self):
        pass

    @torch.set_grad_enabled(True)
    def train_iter(self, trainloader, losses):
        torch.cuda.empty_cache()
        self.set_mode("Train", mask_ratio=self.options["mask_ratio"])

        for x in tqdm(trainloader, ncols=70):
            if self.options['use_gpu']:
                x = x.cuda()

            recon, mask, _ = self.model(x)
            loss = self.model.calculate_loss(recon, x, mask, self.model.patch_size)

            self.optimizer.zero_grad()
            loss.backward()
            
            self.optimizer.step()
            self.scheduler.step()
            
            losses.update(loss.item(), self.options['batch_size'])
        return losses

    @torch.no_grad()
    def eval_iter(self, testloader):
        torch.cuda.empty_cache()
        self.set_mode("Eval")

        list_anomaly_score = []
        for idx, x in enumerate(tqdm(testloader, ncols=70)):
            if self.options['use_gpu']:
                x = x.cuda()
            
            anomaly_score, recon = final_anomaly_score(self.model, x)
            list_anomaly_score.append(anomaly_score.cpu().numpy())

            if idx == len(testloader) - 1:
                sample = (x.cpu().numpy(), recon.cpu().numpy())

        list_anomaly_score = np.concatenate(list_anomaly_score)
        return list_anomaly_score, sample

    def train(self, trainset, evalset):
        trainloader = DataLoader(trainset, batch_size=self.options['batch_size'], shuffle=True)

        loss_hist = {
            'loss': [],
        }

        losses = AverageMeter()
        
        print("Train Start")
        for epoch in range(1, self.options['max_epoch'] + 1):
            losses.reset()

            losses  = self.train_iter(trainloader,
                                      losses)
            
            loss_hist['loss'].append(losses.avg)
            print(f"Epoch: {epoch}, Loss: {losses.avg:.6}")

            # save the best models
            if losses.avg <= min(loss_hist['loss']):
                path_ckpt_best = os.path.join(self.dir_model, "model_best.ckpt")
                self.save_models(path_ckpt_best)
            
            # validate
            if epoch == 1 or epoch % self.options['print_freq'] == 0:
                print("Validation Start")
                result = self.eval(evalset, epoch=epoch)
                
                # save models
                self.save_models(os.path.join(self.dir_model, f"model_{epoch}.ckpt"))
        return loss_hist

    def eval(self, evalset, epoch=None, plot=True):
        evalloader = DataLoader(evalset, batch_size=self.options['batch_size'], shuffle=False)

        result_log = {}
        anomaly_score, sample = self.eval_iter(evalloader)

        result_log["data"] = evalset.dataset["raw_data"]
        result_log["anomaly_score"] = anomaly_score
        result_log["sample"] = sample

        if plot:
            plot_eval(result_log, dir=self.dir_result, epoch=epoch)
            plot_sample(result_log, dir=self.dir_sample, epoch=epoch)
        return result_log
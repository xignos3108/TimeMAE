import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def anomaly_score_patch(model, x):
    """
    return: [B, N_patch]
    """
    recon, _, list_gate_scores = model(x)

    B, T, C = x.shape
    target = x.view(
        B, T // model.patch_size,
        model.patch_size * C
    )

    patch_score = F.mse_loss(
        recon, target, reduction="none"
    ).mean(dim=-1)
    
    # reconstruct_timeseries
    recon = recon.view(B, T, C)
    return patch_score, recon, list_gate_scores

@torch.no_grad()
def anomaly_score_timestep(model, x):
    patch_score, recon = anomaly_score_patch(model, x)

    time_score = patch_score.repeat_interleave(
        model.patch_size, dim=1
    )
    return time_score[:, :x.shape[1]]

def routing_entropy(gate_scores):
    """
    gate_scores: [B, N, k]
    """
    eps = 1e-8
    return -(gate_scores * (gate_scores + eps).log()).sum(dim=-1)

def aggregate_routing_entropy(gate_scores_all):
    """
    gate_scores_all: List[[B, N, E]]
    return:
        entropy_layerwise: [L, B, N]
        entropy_mean:      [B, N]
    """
    entropy_layers = []

    for gate_scores in gate_scores_all:
        entropy = routing_entropy(gate_scores)  # [B, N]
        entropy_layers.append(entropy)

    entropy_layerwise = torch.stack(entropy_layers, dim=0)  # [L, B, N]
    entropy_mean = entropy_layerwise.mean(dim=0)            # [B, N]
    return entropy_layerwise, entropy_mean

@torch.no_grad()
def final_anomaly_score(model, x, alpha=0.1):
    """
    alpha: routing entropy weight
    """
    recon_score, recon, list_gate_scores = anomaly_score_patch(model, x)

    # global reconstruction score
    recon_score = recon_score.mean(dim=1)

    # (선택) routing entropy score
    entropy_layerwise, entropy_mean = aggregate_routing_entropy(list_gate_scores)
    entropy_score = entropy_mean.mean(dim=1)
    return recon_score + alpha * entropy_score, recon

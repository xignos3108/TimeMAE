import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Transformer import RMSNorm, RoPESelfAttention, SparseMoELayer, PatchEmbedding, random_masking
from utilities import reconstruct_timeseries

# def mae_loss(recon, x, mask, patch_size):
#     B, T, C = x.shape
#     target = x.view(B, T // patch_size, patch_size * C)

#     loss = (recon - target).pow(2).mean(dim=-1)
#     return (loss * mask).sum() / mask.sum()

def mae_loss(recon, x, mask, patch_size):
    B, T, C = x.shape
    recon = recon.view(B, T, C)
    
    loss = torch.mean((recon - x)**2)
    return loss

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0,
                 num_experts=8, top_k=1):
        super().__init__()

        self.norm1 = RMSNorm(embed_dim)
        self.attn = RoPESelfAttention(embed_dim, num_heads)

        self.norm2 = RMSNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.moe = SparseMoELayer(
            embed_dim, hidden_dim, num_experts, top_k
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))

        moe_out, gate_scores = self.moe(self.norm2(x))
        x = x + moe_out
        return x, gate_scores

class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim, depth, num_heads, **moe_kwargs):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, **moe_kwargs)
            for _ in range(depth)
        ])
        self.norm = RMSNorm(embed_dim)

    def forward(self, x):
        list_gate_scores = []
        for blk in self.blocks:
            x, gate_scores = blk(x)
            list_gate_scores.append(gate_scores)
        return self.norm(x), list_gate_scores

class TransformerDecoder(nn.Module):
    def __init__(self, embed_dim, depth, num_heads, out_dim, **moe_kwargs):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, **moe_kwargs)
            for _ in range(depth)
        ])
        self.norm = RMSNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, out_dim)

    def forward(self, x):
        for blk in self.blocks:
            x, _ = blk(x)
        return self.proj(self.norm(x))

class TimeMAE(nn.Module):
    def __init__(
        self,
        seq_len,
        patch_size,
        in_chans,
        embed_dim=128,
        encoder_depth=4,
        decoder_depth=2,
        num_heads=4,
        mask_ratio=0.75,
        **moe_kwargs
    ):
        super().__init__()

        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.num_patches = seq_len // patch_size

        self.patch_embed = PatchEmbedding(
            patch_size, in_chans, embed_dim
        )

        self.encoder = TransformerEncoder(
            embed_dim, encoder_depth, num_heads, **moe_kwargs
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.decoder = TransformerDecoder(
            embed_dim, decoder_depth, num_heads,
            out_dim=patch_size * in_chans,
            **moe_kwargs
        )

    def forward(self, x):
        x = self.patch_embed(x)

        x_masked, mask, ids_restore = random_masking(
            x, self.mask_ratio
        )

        z, list_gate_scores = self.encoder(x_masked)

        B, N, D = x.shape
        mask_tokens = self.mask_token.repeat(B, N - z.shape[1], 1)

        z_full = torch.cat([z, mask_tokens], dim=1)
        z_full = torch.gather(
            z_full, 1,
            ids_restore.unsqueeze(-1).expand(-1, -1, D)
        )

        recon = self.decoder(z_full)
        return recon, mask, list_gate_scores
    
    def calculate_loss(self, recon, x, mask, patch_size):
        loss = mae_loss(recon, x, mask, patch_size)
        return loss
import torch
import torch.nn as nn
import torch.nn.functional as F

# class PatchEmbedding(nn.Module):
#     def __init__(self, patch_size, in_chans, embed_dim):
#         super().__init__()
#         self.patch_size = patch_size
#         self.proj = nn.Linear(patch_size * in_chans, embed_dim)

#     def forward(self, x):
#         # x: [B, T, C]
#         B, T, C = x.shape
#         assert T % self.patch_size == 0
#         x = x.view(B, T // self.patch_size, self.patch_size * C)
#         return self.proj(x)

class PatchEmbedding(nn.Module):
    def __init__(self, patch_size, in_chans, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        
        self.proj = nn.Conv1d(
            in_channels=in_chans, 
            out_channels=embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )

    def forward(self, x):
        x = x.transpose(1, 2) 
        x = self.proj(x)
        x = x.transpose(1, 2)
        return x
    
def random_masking(x, mask_ratio):
    """
    x: [B, N, D]
    """
    B, N, D = x.shape
    len_keep = int(N * (1 - mask_ratio))

    noise = torch.rand(B, N, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(
        x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D)
    )

    mask = torch.ones(B, N, device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return x_masked, mask, ids_restore

# class RMSNorm(nn.Module):
#     def __init__(self, dim, eps=1e-8):
#         super().__init__()
#         self.eps = eps
#         self.weight = nn.Parameter(torch.ones(dim))

#     def forward(self, x):
#         norm = x.pow(2).mean(dim=-1, keepdim=True).sqrt()
#         return x / (norm + self.eps) * self.weight

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.mean(
            x.float() ** 2, dim=-1, keepdim=True
        )
        x = x * torch.rsqrt(rms + self.eps)
        return x * self.weight

def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        return torch.cat([freqs, freqs], dim=-1)

def apply_rope(x, rope):
    # x: [B, N, H, D]
    rope = rope[:x.shape[1]]
    cos = rope.cos()[None, :, None, :]
    sin = rope.sin()[None, :, None, :]
    return (x * cos) + (rotate_half(x) * sin)

class RoPESelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x):
        B, N, D = x.shape

        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)

        rope = self.rope(N, x.device)
        q = apply_rope(q, rope)
        k = apply_rope(k, rope)

        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)

class Expert(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)

class TopKGating(nn.Module):
    def __init__(self, dim, num_experts, k=1):
        super().__init__()
        self.k = k
        self.gate = nn.Linear(dim, num_experts)

    def forward(self, x):
        scores = torch.softmax(self.gate(x), dim=-1)
        gate_scores, expert_ids = torch.topk(scores, self.k, dim=-1)
        return expert_ids, gate_scores

class SharedExpertPool(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts):
        super().__init__()
        self.experts = nn.ModuleList([
            Expert(dim, hidden_dim) for _ in range(num_experts)
        ])

    def forward(self, x, expert_ids):
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            mask = (expert_ids == i).any(dim=-1)
            if mask.any():
                out[mask] += expert(x[mask])
        return out

class SparseMoELayer(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts=8, top_k=1):
        super().__init__()
        self.gating = TopKGating(dim, num_experts, top_k)
        self.expert_pool = SharedExpertPool(dim, hidden_dim, num_experts)

    def forward(self, x):
        expert_ids, gate_scores = self.gating(x)
        expert_out = self.expert_pool(x, expert_ids)
        return expert_out * gate_scores.sum(dim=-1, keepdim=True), gate_scores
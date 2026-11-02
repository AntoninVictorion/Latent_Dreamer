import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim*3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        # B: batch size, N: number of tokens, D: embedding dimension
        B, N, D= x.shape

        self.qkv = nn.Linear(dim, dim * 3)
        qkv = self.qkv(x).reshape(B,N,3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k,v)
        return self.proj(x.transpose(1,2).reshape(B,N,D))

        

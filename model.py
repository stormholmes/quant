import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import LabelEncoder
from config import Config

class MultiScaleConv1d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv3 = nn.Conv1d(in_channels, out_channels // 4, 3, padding=1)
        self.conv5 = nn.Conv1d(in_channels, out_channels // 4, 5, padding=2)
        self.conv9 = nn.Conv1d(in_channels, out_channels // 2, 9, padding=4)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x = x.permute(0, 2, 1)  
        c3 = self.conv3(x)
        c5 = self.conv5(x)
        c9 = self.conv9(x)
        out = torch.cat([c3, c5, c9], dim=1)
        out = self.bn(out)
        out = self.act(out)
        return out.permute(0, 2, 1)

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  
        output = x.div(keep_prob) * random_tensor
        return output

class DropPathTransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.5, drop_path=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.activation = nn.GELU()
        
    def forward(self, src):
        src2 = self.norm1(src)
        src2, _ = self.self_attn(src2, src2, src2)
        src = src + self.drop_path(self.dropout1(src2))
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.drop_path(self.dropout2(src2))
        return src

class StockTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=4, dropout=0.5, num_layers=3, max_drop_path=0.1):
        super().__init__()
        
        # 🚀 引入 Stock ID Embedding 层
        self.stock_emb = nn.Embedding(Config.NUM_STOCKS, Config.EMBED_DIM)
        
        # 特征投影层需要容纳原本的 input_size + 股票基因维度
        self.feature_proj = nn.Linear(input_size + Config.EMBED_DIM, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, Config.SEQ_LENGTH, d_model))
        
        self.multi_conv = nn.Sequential(
            MultiScaleConv1d(d_model, d_model),
            nn.Dropout(dropout * 0.5)
        )
        
        dpr = [x.item() for x in torch.linspace(0, max_drop_path, num_layers)]
        self.layers = nn.ModuleList([
            DropPathTransformerLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=dropout, drop_path=dpr[i]
            ) for i in range(num_layers)
        ])
        
        self.final_norm = nn.LayerNorm(d_model)
        self.cs_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.cs_norm = nn.LayerNorm(d_model)
        self.cs_dropout = nn.Dropout(dropout)
        
        self.fc_reg = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1: nn.init.xavier_uniform_(p)

    def forward(self, x, dates, stock_ids):
        # 1. 提取股票 ID 的 Embedding 并进行广播拼接
        # stock_ids Shape: [B] -> [B, 1, E] -> [B, Seq_Len, E]
        emb = self.stock_emb(stock_ids).unsqueeze(1).expand(-1, x.size(1), -1)
        x = torch.cat([x, emb], dim=-1)  # 拼接特征
        
        # 2. 独立的时序特征提取
        x = self.feature_proj(x) + self.pos_encoder[:, :x.size(1), :]
        x = self.multi_conv(x)
        for layer in self.layers:
            x = layer(x)
        out = self.final_norm(x)
        last_out = out[:, -1, :]

        # 3. 截面交互 (股票之间的资金横向博弈)
        if dates is not None and last_out.size(0) > 1:
            cs_input = last_out.unsqueeze(0)  
            dates_row = dates.unsqueeze(0)  
            dates_col = dates.unsqueeze(1)  
            attn_mask = (dates_col != dates_row) 
            
            cs_out, _ = self.cs_attn(cs_input, cs_input, cs_input, attn_mask=attn_mask)
            last_out = self.cs_norm(last_out + self.cs_dropout(cs_out.squeeze(0)))

        reg_out = self.fc_reg(last_out)
        return reg_out

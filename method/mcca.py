"""Multi-perspective Convolutional Cross-modal Attention (MCCA)."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Cross-modal attention shared by the patch and strip paths.
class CrossModalAttention(nn.Module):
    def __init__(self, dim_t, dim_out, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads
        self.dim_out = dim_out
        self.scale = dim_out ** -0.5

        # 关键修改1：调整Conv1d的输入通道数
        self.q_proj_pre = nn.Conv1d(
            in_channels=dim_t,  # 对应F_t的通道维度
            out_channels=dim_out,
            kernel_size=1
        )

    def forward(self, F_t, F_s):
        B1, C1, N1 = F_t.shape  # [1, 768, 2] (注意维度顺序)
        B2, N2, C2 = F_s.shape  # [1, 1369, 768]
        assert B1 == B2

        # 1. 归一化F_s
        F_s_normalized = F_s / (F_s.norm(dim=-1, keepdim=True) + 1e-6)

        # 关键修改2：正确处理F_t的投影
        # F_t是[1,768,2]，直接作为Conv1d输入
        q_proj = self.q_proj_pre(F_t)  # [1, dim_out, 2]
        q_t = q_proj.permute(0, 2, 1)  # [1, 2, dim_out]
        q_t = q_t.reshape(B1, N1, self.num_heads, self.head_dim)  # [1, 2, 4, 192]

        # 3. 处理F_s的多头拆分
        k_s = F_s_normalized.reshape(B2, N2, self.num_heads, self.head_dim)
        v_s = F_s_normalized.reshape(B2, N2, self.num_heads, self.head_dim)

        # 关键修改3：修正注意力计算
        attn_t = torch.einsum('bnhd,bmhd->bnmh', q_t, k_s) * self.scale
        attn_t = attn_t.softmax(dim=-2)  # 在视觉序列维度(1369)上归一化

        # 5. 加权求和
        F_t_a = torch.einsum('bnmh,bmhd->bnhd', attn_t, v_s)  # [1, 2, 4, 192]
        F_t_a = F_t_a.reshape(B1, N1, self.dim_out)  # [1, 2, 768]

        # 关键修改4：正确的残差连接
        F_t = F_t.permute(0, 2, 1)  # [1, 2, 768]
        F_t_a = F_t_a + F_t
        #F_t_a = F_t_a / (F_t_a.norm(dim=-1, keepdim=True) + 1e-6)

        return F_t_a, F_s_normalized

    def forward_strip_path(self, F_t, F_row, F_col):
        B1, C1, N1 = F_t.shape  # [1, 768, 2] (注意维度顺序)
        B2, N2, C2 = F_row.shape  # [1, 37, 768]
        B3, N3, C3 = F_col.shape  # [1, 37, 768]

        # 1. 正确处理F_t的投影
        # F_t是[1,768,2]，直接作为Conv1d输入
        q_proj = self.q_proj_pre(F_t)  # [1, dim_out, 2]
        q_t = q_proj.permute(0, 2, 1)  # [1, 2, dim_out]
        q_t = q_t.reshape(B1, N1, self.num_heads, self.head_dim)  # [1, 2, 4, 192]

        # 2. 归一化F_s
        F_row = F_row / (F_row.norm(dim=-1, keepdim=True) + 1e-6)
        F_col = F_col / (F_col.norm(dim=-1, keepdim=True) + 1e-6)

        k_row = F_row.reshape(B2, N2, self.num_heads, self.head_dim)
        k_col = F_col.reshape(B3, N3, self.num_heads, self.head_dim)

        # 3. 注意力
        attn_row = torch.einsum('bnhd,bmhd->bnmh', q_t, k_row) * self.scale
        attn_col = torch.einsum('bnhd,bmhd->bnmh', q_t, k_col) * self.scale

        attn_row = attn_row.softmax(dim=-2)
        attn_col = attn_col.softmax(dim=-2)

        # 4. 二维注意力
        attn_cross = torch.einsum("bnix,bnjx->bnijx", attn_row, attn_col)
        attn_cross = attn_cross.reshape(B1, N1, N2*N3, self.num_heads)  # [B, N_t, H*W, Hh]

        # 5. 构造v_s
        v_s = (F_row.unsqueeze(2) * F_col.unsqueeze(1)).view(B2, N2 * N3, C2)  # [B, H*W, 768]
        v_s = v_s.reshape(B2, N2 * N3, self.num_heads, self.head_dim)

        # 6. 加权求和
        F_t_sti = torch.einsum("bnmh,bmhd->bnhd", attn_cross, v_s)  # [B, N_t, Hh, Dh]
        F_t_sti = F_t_sti.reshape(B1, N1, self.dim_out)

        return F_t_sti


# Row and column convolutions with patch and strip aggregation.
class MCCA(nn.Module):
    def __init__(self, dim_in, dim_out, k):
        super().__init__()
        self.fc_13 = nn.ModuleList(
            [
                nn.Conv2d(dim_in, dim_out, kernel_size=(1, 3), padding="same")
                for _ in range(k)
            ]
        )
        self.fc_31 = nn.ModuleList(
            [
                nn.Conv2d(dim_in, dim_out, kernel_size=(3, 1), padding="same")
                for _ in range(k)
            ]
        )

    def forward(self, model, patch_token_layer, layer, text_feature):
        if len(patch_token_layer.shape) == 3:
            x = patch_token_layer.view(
                patch_token_layer.shape[0],
                int(np.sqrt(patch_token_layer.shape[1])),
                int(np.sqrt(patch_token_layer.shape[1])),
                patch_token_layer.shape[2],
            )
            # print(x.shape)=([1(B), 37(H), 37(W), 768(text)])
            x = x.permute(0, 3, 1, 2)
            x_row = self.fc_13[layer](F.adaptive_avg_pool2d(x, (1,int(np.sqrt(patch_token_layer.shape[1])))))
            x_col = self.fc_31[layer](F.adaptive_avg_pool2d(x, (int(np.sqrt(patch_token_layer.shape[1])),1)))

            x_row_3d = (x_row.permute(0, 2, 3, 1).view(x_row.shape[0], -1, x_row.shape[1]))
            x_col_3d = (x_col.permute(0, 2, 3, 1).view(x_col.shape[0], -1, x_col.shape[1]))

            patch_path, dense_feature = model.RCA(text_feature, patch_token_layer)
            strip_path = model.RCA.forward_strip_path(text_feature, x_row_3d, x_col_3d)

            F_t_a = patch_path + strip_path
            F_t_a = F_t_a / (F_t_a.norm(dim=-1, keepdim=True) + 1e-6)

            return F_t_a , dense_feature

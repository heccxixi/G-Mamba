import torch
import math
import torch.nn.functional as F
from torch import Tensor
from torch_sparse import SparseTensor
from einops import rearrange, repeat, einsum
import torch.nn as nn
from torch.nn import Parameter
from sklearn.decomposition import PCA 
import numpy as np

class ChannelAttention(nn.Module):
    """Channel Attention Module"""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c = x.size()[:2]
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        return x * (avg_out + max_out).view(b, c, 1, 1)

class Conv_block(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Conv_block, self).__init__()
        
        
        self.conv2d_1 = nn.Sequential(
            # Use the adjusted pca_dim for the input channels
            nn.Conv2d(in_channels, out_channels, 1, padding=0),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.conv2d_3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.conv2d_5 = nn.Sequential(
           nn.Conv2d(in_channels, out_channels, 5, padding=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.conv2d_7 = nn.Sequential(
           nn.Conv2d(in_channels, out_channels, 7, padding=3),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.fushion = nn.Conv2d(out_channels*4, out_channels, 1, padding=0)

    def forward(self, x):
        x1 = self.conv2d_1(x)
        x3 = self.conv2d_3(x)
        x5 = self.conv2d_5(x)
        x7 = self.conv2d_7(x)
        out = torch.cat((x1, x3, x5, x7), dim=1)
        out = self.fushion(out)

        return out
    
class HSI_Processor(nn.Module):
    """Hyperspectral Image Processor with PCA preprocessing
    实际采用点卷积进行降维"""

    def __init__(self, band=144, pca_dim=64, embed_dim=64):
        super().__init__()
        # self.channel_att = ChannelAttention(band)
        self.pca = nn.Conv2d(band, pca_dim, 1, padding=0)

        # Feature extraction
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 4, (3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(4),
            nn.GELU(),
        )
        self.conv2d = nn.Sequential(
            # Use the adjusted pca_dim for the input channels
            nn.Conv2d(4 * pca_dim, embed_dim, 3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        # self.Multi_conv = Conv_block(embed_dim, embed_dim)

    def forward(self, x):
        # PCA reduction [B,C,H,W] -> [B,pca_dim,H,W]
        # x = self.channel_att(x)
        x = self.pca(x)
        # 3D convolution processing
        b, c, h, w = x.shape
        x = x.view(b, 1, c, h, w)
        x = self.conv3d(x)
        x = x.view(b, -1, h, w)
        x = self.conv2d(x)
        # out = self.Multi_conv(x)
        return x
        # return self.conv2d(out)

class LiDAR_Processor(nn.Module):
    """LiDAR Feature Extractor with spatial attention
    使用卷积升维度"""

    def __init__(self, band=1, embed_dim=64):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(band, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, embed_dim, 3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x):
        return self.feature_extractor(x)


class ActionNet(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.net = GCN_mamba_liner(args.d_inner, 2, with_bias=True)
        self.dropout = torch.nn.Dropout(0.6)
        self.act = torch.nn.ReLU()
        self.reset_parameters()
    def reset_parameters(self):
        self.net.reset_parameters()

    def forward(self, x) -> Tensor:

        x = self.dropout(self.net(x))

        return x
    
class GCN_mamba_liner(torch.nn.Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, with_bias=False):
        super(GCN_mamba_liner, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if with_bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        # Xavier/Glorot 初始化，weight, bais值会在 [-stdv, stdv] 这个区间内随机、均匀地选取
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input):
        output = input @ self.weight
        # output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'
    
class GCN_mamba_Net(torch.nn.Module):
    def __init__(self, hsi_bands, lidar_bands, args, num_classes=15):
        super(GCN_mamba_Net, self).__init__()
        self.dropout = args.mamba_dropout
        self.args = args

        self.hsi_net = HSI_Processor(hsi_bands)
        self.lidar_net = LiDAR_Processor(lidar_bands)

        # Learnable fusion coefficients
        self.coeff1 = torch.nn.Parameter(torch.Tensor([0.5]))
        self.coeff2 = torch.nn.Parameter(torch.Tensor([0.5]))
        # self.coeff3 = torch.nn.Parameter(torch.Tensor([0.5]))
        # Cross-modal projections for adjacency construction (Q from HSI, K from LiDAR)
        self.q_proj = nn.Linear(64, args.d_model)
        self.k_proj = nn.Linear(64, args.d_model)
        self.v_proj = nn.Linear(64, args.d_model)

        self.layer_num = args.layer_num
        self.lin1 = GCN_mamba_liner(64, args.d_model, with_bias=args.bias)

        self.mamba1 = GCN_mamba_block(args)
        self.mamba2 = GCN_mamba_block(args)
        self.norm_1 = RMSNorm(args.d_model)
        self.norm_2 = RMSNorm(args.d_model)
        self.lin2 = GCN_mamba_liner(args.d_model, num_classes, with_bias=args.bias)
        
        self.register_buffer('pos_lambda', torch.Tensor([1.0]))
        self.register_buffer('pos_sigma_scale', torch.Tensor([0.25]))
        self.reset_parameters()
    
    def getmamba(self):
        return self.mamba
    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()

    def forward(self, hsi, lidar):
        #融合特征
        hsi_feat = self.hsi_net(hsi)
        lidar_feat = self.lidar_net(lidar)
        
        fused_x = self.coeff1 * hsi_feat + (1-self.coeff1) * lidar_feat
        
        # 构建跨模态注意力作为邻接矩阵
        A = self.construct_A(hsi_feat, lidar_feat, fused_x)
        adj_relation = A.clone().to_dense().to(fused_x.device)
        A_dis = adj_relation.clone().to(fused_x.device)

        # Adjust the code to handle multiple batches
        B, C, H, W = fused_x.shape
        N = H * W

        # Reshape fused_x to handle multiple batches
        x_seq_hsi = self._reshape_to_sequence(hsi_feat)  # [B, N, C], N=H*W, C=64
        x_seq_hsi = self.lin1(x_seq_hsi).reshape(B, N, -1)  # Keep batch dimension

        # Process batch at once
        A_batch = self.normalize_adj_dense(A).to(fused_x.device)
        
        #hsi分支
        y1_agg, _, _ = self.mamba1(self.norm_1(x_seq_hsi), adj_relation, A_batch, self.args.layer_num)
        y1_agg = y1_agg + x_seq_hsi
        y1_agg = self.norm_2(y1_agg)
        y1_agg = F.dropout(y1_agg, p=self.dropout, training=self.training)

        x_seq_lidar = self._reshape_to_sequence(lidar_feat)  # [B, N, C], N=H*W, C=64
        x_seq_lidar = self.lin1(x_seq_lidar).reshape(B, N, -1)  # Keep batch dimension

        # Process batch at once
        # A_batch = self.normalize_adj_dense(A).to(fused_x.device)
        #lidar分支
        y2_agg, _, _ = self.mamba2(self.norm_1(x_seq_lidar), adj_relation, A_batch, self.args.layer_num)
        y2_agg = y2_agg + x_seq_lidar
        y2_agg = self.norm_2(y2_agg)
        y2_agg = F.dropout(y2_agg, p=self.dropout, training=self.training)

        y = self.coeff1 * y1_agg + (1 - self.coeff1) * y2_agg

        # Apply adjacency matrix to each batch
        # y = torch.bmm(A_dis, y)  # Batch matrix multiplication
        y = self.lin2(y)

        out = y.mean(dim=1)  # Mean over spatial dimensions

        return out
    
    def construct_A(self, hsi_feat, lidar_feat, fused_x, top_k=None):
        A_1 = self.cross_modal_adj(hsi_feat, lidar_feat)
        A_2 = self.cross_modal_adj(lidar_feat, hsi_feat)
        A1 = A_1 * self.coeff1 + A_2 * (1 - self.coeff1)
        x = fused_x.permute(0,2,3,1).reshape(hsi_feat.shape[0], -1, hsi_feat.shape[1])  # B,N,C
        A2 = self._build_adjacency_dis(x, fused_x.shape[2], fused_x.shape[3])
        A = A1 + A2

        if top_k is not None and top_k > 0:
            # 保留每行 top_k
            topk_vals, topk_idx = torch.topk(A, top_k, dim=-1)
            mask = torch.zeros_like(A)
            mask.scatter_(-1, topk_idx, 1.0)
            A = A * mask
            # 重新归一化每行
            row_sum = A.sum(dim=-1, keepdim=True)
            A = A / (row_sum + 1e-12)
        else:
            # 归一化
            min_vals = A.min()
            max_vals = A.max()
            A = (A - min_vals) / (max_vals - min_vals + 1e-12)
            # 改进：将 A 二值化为 0-1 矩阵
            # 使用均值作为阈值，大于均值的设为 1，小于等于均值的设为 0
            # 这样可以得到更稀疏、更明确的图结构
            threshold = A.mean()
            A = (A > threshold).float()
        
        return A

    def normalize_adj_dense(self, adj):
        # adj: [B, N, N]
        B, N, _ = adj.shape
        device = adj.device
        # Add identity
        eye = torch.eye(N, device=device).unsqueeze(0).expand(B, N, N)
        adj = adj * (1 - eye) + eye
        deg = adj.sum(dim=2) # [B, N]
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
        # D^-0.5 * A * D^-0.5
        adj = deg_inv_sqrt.unsqueeze(2) * adj * deg_inv_sqrt.unsqueeze(1)
        
        return adj
    
    def _reshape_to_sequence(self, x):
        B, C, H, W = x.size()
        return x.view(B, C, H * W).permute(0, 2, 1)  # [B, N, C], N=H*W
    
    def _build_adjacency_dis(self, x, H, W):
        """基于高斯距离构建空间邻接矩阵,并添加中心像素偏置"""
        b, N, C = x.size()

        device = x.device
        coords = torch.cartesian_prod(torch.arange(H, device=device), torch.arange(W, device=device)).float()  # (N, 2)
        adjacency_list = []
        for b in range(x.size(0)):
            dist_matrix = torch.cdist(x[b], x[b], p=2)  # (N, N)
            sigma = 1.0
            adjacency = torch.exp(-dist_matrix ** 2 / (2 * sigma ** 2))  # (N, N)
            # ...中心偏置等...
            adjacency_list.append(adjacency)
        adjacency = torch.stack(adjacency_list, dim=0)  # [B, N, N]  # (N, N)
        sigma = 1.0
        adjacency = torch.exp(-adjacency ** 2 / (2 * sigma ** 2))  # (N, N)

        # 针对中心像素坐标的空间bias
        center = torch.tensor([(H - 1) / 2.0, (W - 1) / 2.0], device=device).float()  # [2]
        dists_to_center = torch.cdist(coords, center.view(1, 2)).squeeze(-1)  # [N]
        sigma_center = self.pos_sigma_scale * max(H, W)
        center_bias = torch.exp(-(dists_to_center ** 2) / (2.0 * (sigma_center ** 2)))  # [N]
        # 将中心偏置加到每一列（被关注节点）
        adjacency = adjacency + self.pos_lambda * center_bias.view(1, -1)

        adjacency = adjacency / adjacency.sum(dim=1, keepdim=True)

        return adjacency

    def cross_modal_adj(self, hsi_feat: Tensor, lidar_feat: Tensor, top_k: int = None, thresh: float = None, temperature: float = 1.0) -> Tensor:
        """
        构建跨模态邻接矩阵（Q from HSI, K from LiDAR）并返回每个批次的稠密邻接矩阵。

        计算流程：
        1. 将 `hsi_feat` 和 `lidar_feat` 通过 `_reshape_to_sequence` 转为 [B, N, C]。
        2. Q = q_proj(hsi_seq)，K = k_proj(lidar_seq)。
        3. scores = (Q @ K^T) / sqrt(d_k)。对 rows 做 softmax 得到行归一化的邻接权重。
        4. 可选：使用 `top_k` 保留每行最大的 k 个连接，或使用 `thresh` 以阈值稀疏化；随后重新归一化行和以保证每行和为 1（避免 0 除法）。

        参数：
        - hsi_feat: [B, C, H, W] 的张量（来自 HSI 分支）
        - lidar_feat: [B, C, H, W] 的张量（来自 LiDAR 分支）
        - top_k: 可选，保留每行 top_k 最大的连接
        - thresh: 可选，阈值（>thresh 保留）
        - temperature: softmax 的温度缩放

        返回：
        - adj: [B, N, N] 的稠密邻接张量（float），每行已归一化。
        """
        # 输入检查
        assert hsi_feat.dim() == 4 and lidar_feat.dim() == 4, "hsi_feat 和 lidar_feat 需为 [B,C,H,W]"

        B, C, H, W = hsi_feat.shape
        N = H * W

        # 变为序列形式 [B, N, C]
        q_seq = self._reshape_to_sequence(hsi_feat)  # [B, N, C]
        k_seq = self._reshape_to_sequence(lidar_feat)  # [B, N, C]

        # 投影到同一维度
        Q = self.q_proj(q_seq)  # [B, N, d]
        K = self.k_proj(k_seq)  # [B, N, d]
        V = self.v_proj(k_seq)  # [B, N, d]

        d_k = Q.size(-1)

        # 计算缩放点积得分
        scores = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(max(1, d_k))  # [B, N, N]
        # scores = torch.matmul(scores, V)  # [B, N, D]

        # softmax（按行）
        attn = torch.softmax(scores / max(1e-9, temperature), dim=-1)

        # 可选稀疏化：top_k 或 阈值
        if top_k is not None and top_k > 0 and top_k < N:
            # 保留每行 top_k
            topk_vals, topk_idx = torch.topk(attn, top_k, dim=-1)
            mask = torch.zeros_like(attn)
            mask.scatter_(-1, topk_idx, 1.0)
            attn = attn * mask
            # 重新归一化每行
            row_sum = attn.sum(dim=-1, keepdim=True)
            attn = attn / (row_sum + 1e-12)

        if thresh is not None:
            mask = (attn > thresh).float()
            attn = attn * mask
            row_sum = attn.sum(dim=-1, keepdim=True)
            attn = attn / (row_sum + 1e-12)

        return attn


class GCN_mamba_block(torch.nn.Module):
    def __init__(self, args):
        super(GCN_mamba_block, self).__init__()
        self.args = args
        self.in_proj = GCN_mamba_liner(args.d_model, args.d_inner * 2, with_bias=args.bias) 
        self.x_proj = GCN_mamba_liner(args.d_inner, args.dt_rank + args.d_state * 2, with_bias=args.bias)
        self.dropout = args.dropout
        self.dt_proj = GCN_mamba_liner(args.dt_rank, args.d_inner, with_bias=args.bias)
        self.bns = torch.nn.ModuleList()

        for i in range(args.layer_num-1):
            self.bns.append(torch.nn.BatchNorm1d(args.d_inner))

        A = repeat(torch.arange(1, args.d_state + 1), 'n -> d n', d=args.d_inner)

        self.A_log = torch.nn.Parameter(torch.log(A)) # shape (d_in, d_state)
        self.D = torch.nn.Parameter(torch.ones(args.d_inner))
        # self.out_proj = GCN_mamba_liner(args.d_inner * args.d_state, args.d_model, with_bias=args.bias) 
        self.out_proj = GCN_mamba_liner(args.d_inner, args.d_model, with_bias=args.bias) 
        self.in_act_net = ActionNet(args)
        self.out_act_net = ActionNet(args)
        
        # Learnable weights for layer aggregation
        self.layer_weights = nn.Parameter(torch.ones(args.layer_num))
        
        self.reset_parameters()

    def reset_parameters(self):
        self.in_proj.reset_parameters()
        self.x_proj.reset_parameters()
        self.dt_proj.reset_parameters()
        self.out_proj.reset_parameters()
        self.in_act_net.reset_parameters()
        self.out_act_net.reset_parameters()


    def forward(self, x, adj_relation, adj, layer_num, return_layers: bool = False):
        # 重置辅助损失
        self.aux_loss = 0
        
        # x: [B, N, C]
        B, N, C = x.shape
        
        expanded_x = x.unsqueeze(2)
        x = expanded_x.expand(B, N, layer_num, C)
        x_and_res = self.in_proj(x)  # shape (B, N, L, 2 * d_in)
        (x, res) = x_and_res.split(split_size=[self.args.d_inner, self.args.d_inner], dim=-1)   # shape (B, N, L, d_in)

        x = F.relu(x)
        y, adj_relation, adj = self.ssm(x, self.args, adj_relation, adj) # shape(B, N, L, d_in)
        y = y * F.relu(res)

        # return y[:, :, -1, :], adj_relation, adj  # Return only the last layer output

        output_per_layer = self.out_proj(y) # (B, N, L, d_model)
        
        # Weighted aggregation of all layers
        weights = F.softmax(self.layer_weights, dim=0)
        output_agg = torch.einsum('bnld,l->bnd', output_per_layer, weights)
        
        if return_layers:
            return output_agg, output_per_layer, adj_relation, adj
        else:
            return output_agg, adj_relation, adj
    
    def ssm(self, x, args, adj_relation, adj):

        (d_in, n) = self.A_log.shape
        A = -torch.exp(self.A_log.float())  # shape (d_in, n)
        D = self.D.float()
        
        x_dbl = self.x_proj(x)  # (B, N, L, dt_rank + 2*n)
        (delta, B, C) = x_dbl.split(split_size=[self.args.dt_rank, n, n], dim=-1)  
        delta = F.softplus(self.dt_proj(delta))  # (B, N, L, d_in)
        
        y, adj_relation, adj = self.selective_scan(x, adj_relation, delta, A, B, C, D, args, adj)
        
        return y, adj_relation, adj 

    
    def selective_scan(self, u, adj_relation, delta, A, B, C, D, args, adj):

        (B_batch, N, L, d_in) = u.shape
        n = A.shape[1]

        # deltaA: (B, N, L, d_in, n)
        deltaA = torch.exp(einsum(delta, A, 'b n l d_in, d_in k -> b n l d_in k'))
        # deltaB_u: (B, N, L, d_in, n)
        deltaB_u = einsum(delta, B, u, 'b n l d_in, b n l k, b n l d_in -> b n l d_in k')

        x = torch.zeros((B_batch, N, d_in, n), device=deltaA.device)
        ys = [] 
        for i in range(args.layer_num):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]

            # y: (B, N, d_in)
            y = einsum(x, C[:, :, i, :], 'b n d_in k, b n k -> b n d_in')
            x = F.dropout(x, p=self.dropout, training=self.training)
            
            # Graph convolution
            # x: (B, N, d_in, n) -> (B, N, d_in*n)
            x_flat = x.reshape(B_batch, N, d_in * n)
            x_flat = torch.bmm(adj, x_flat)
            x = x_flat.reshape(B_batch, N, d_in, n)
            
            # Dynamic graph structure learning
            # in_logits = self.in_act_net(x=y)  # (B, N, 2)
            # out_logits = self.out_act_net(x=y)  # (B, N, 2)
            # temp = 0.01 
            # temp = getattr(args, 'temp', 0.01)
        
            # in_probs = F.gumbel_softmax(logits=in_logits, tau=temp, hard=True)
            # out_probs = F.gumbel_softmax(logits=out_logits, tau=temp, hard=True)
            
            # adj = self.update_adj(adj_relation, in_probs[:, :, 0], out_probs[:, :, 0])
            adj_relation = adj # Keep dense for next iteration

            adj = self.normalize_adj(adj_relation)

            ys.append(y)
        
        y = torch.stack(ys, dim=2)  # shape (B, N, L, d_in)
        y = y + u * D

        return y, adj_relation, adj
    
    def update_adj(self, adj_relation, keep_in_prob, keep_out_prob):
        # adj_relation: [B, N, N]
        # keep_in_prob: [B, N]
        # keep_out_prob: [B, N]
        
        mask = keep_in_prob.unsqueeze(2) * keep_out_prob.unsqueeze(1) # [B, N, 1] * [B, 1, N] -> [B, N, N]
        return adj_relation * mask
    
    def normalize_adj(self, adj):
        # adj: [B, N, N]
        
        B, N, _ = adj.shape
        device = adj.device
        
        # Add identity
        eye = torch.eye(N, device=device).unsqueeze(0).expand(B, N, N)
        adj = adj * (1 - eye) + eye
        
        deg = adj.sum(dim=2) # [B, N]
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0
        
        # D^-0.5 * A * D^-0.5
        adj = deg_inv_sqrt.unsqueeze(2) * adj * deg_inv_sqrt.unsqueeze(1)
        
        return adj



class RMSNorm(torch.nn.Module):
    '''
    Root Mean Square Normalization实现，这是一种比 LayerNorm 更高效的归一化方法
    '''
    def __init__(self,
                 d_model: int,
                 eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(d_model))

    def forward(self, x):

        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

        return output


class LayerwiseCrossModalFusion(nn.Module):
    """
    分层跨模态融合：对每一层 (L) 的 HSI/LiDAR 表征进行融合。
    输入: y_hsi_layers, y_lidar_layers: [B, N, L, d]
    输出: fused_layers: [B, N, L, d]
    模式 gate: 通过逐层门控 (sigmoid) 融合。
    可扩展支持 cross_attn 等高级方式。
    """
    def __init__(self, d: int, mode: str = 'gate'):
        super().__init__()
        self.d = d
        self.mode = mode
        if mode == 'gate':
            self.gate = nn.Linear(2 * d, 1)
        else:
            # 预留：其他模式的必要投影
            self.gate = nn.Linear(2 * d, 1)

    def forward(self, y_hsi_layers: Tensor, y_lidar_layers: Tensor, coeff: Tensor = None) -> Tensor:
        # y_* shape: [B, N, L, d]
        assert y_hsi_layers.shape == y_lidar_layers.shape
        B, N, L, d = y_hsi_layers.shape
        if self.mode == 'gate':
            # 拼接特征做逐层门控
            cat = torch.cat([y_hsi_layers, y_lidar_layers], dim=-1)  # [B,N,L,2d]
            g = torch.sigmoid(self.gate(cat))  # [B,N,L,1]
            fused = g * y_hsi_layers + (1.0 - g) * y_lidar_layers
        else:
            # 退化为加权平均
            alpha = 0.5 if coeff is None else float(coeff.detach().cpu().item())
            fused = alpha * y_hsi_layers + (1.0 - alpha) * y_lidar_layers
        return fused

class LayerAttentionAggregator(nn.Module):
    """
    层注意力聚合：把 [B, N, L, d] 通过沿 L 维的注意力压缩为 [B, N, d]。
    """
    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=d, num_heads=heads, batch_first=True)

    def forward(self, x_layers: Tensor) -> Tensor:
        # x_layers: [B, N, L, d]
        B, N, L, d = x_layers.shape
        x_seq = x_layers.view(B * N, L, d)  # [B*N, L, d]
        # 使用自身作为 Q,K,V，输出 [B*N, L, d]
        out, _ = self.mha(x_seq, x_seq, x_seq)
        # 聚合 L 维：均值或取第一个 token，这里用均值
        out = out.mean(dim=1)  # [B*N, d]
        return out.view(B, N, d)

#________________________________________________________
# 消融实验：基础 GCN 模型
class GCN(nn.Module):
    """Dual-channel GCN compatible with analysis tools"""

    def __init__(self, embed_dim, layers_count):
        super().__init__()
        self.layers = nn.ModuleList([
            GCNLayer(embed_dim, embed_dim) for _ in range(layers_count)
        ])
        self.input_adapter = nn.Identity()  # Dummy input adapter

    def forward(self, H, A):
        H = self.input_adapter(H)  # Adapter maintains input tracking
        for layer in self.layers:
            H, A = layer(H, A)
        return H


class GCNLayer(nn.Module):
    """Dynamic Dimension GCN Layer"""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.feature_transform = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, H, A):
        B, N, _ = H.shape

        # Dynamic identity matrix (fixes dimension mismatch)
        I = torch.eye(N, device=H.device).unsqueeze(0).expand(B, -1, -1)  # [B, N, N]
        A_hat = A + I

        # Degree matrix calculation
        D_inv_sqrt = torch.pow(A_hat.sum(dim=2).clamp(min=1e-6), -0.5)
        D_hat = torch.einsum('bi,bij,bj->bij', D_inv_sqrt, A_hat, D_inv_sqrt)

        # Feature transformation，它接收形状 (B * N, F)，输出形状 (B * N, F')
        H_transformed = self.feature_transform(H.reshape(-1, H.size(-1))).view(B, N, -1)
        return torch.bmm(D_hat, H_transformed), A   #使用 torch.bmm()实现（batch matrix multiply）


if __name__ == "__main__":
    from thop import profile
    import argparse
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = DAHGM(144, 1, 15).to(device)
    
    parser = argparse.ArgumentParser("GCNMamba")
    # GCN_mamba parameters
    parser.add_argument('--dropout', type=float, default=0.6, help='dropout for neural networks.')
    parser.add_argument('--d_model', type=int, default=72, help='hidden units.')
    parser.add_argument('--d_inner', type=int, default=72, help='')
    parser.add_argument('--dt_rank', type=int, default=4, help='')
    parser.add_argument('--d_state', type=int, default=4, help='')
    parser.add_argument('--bias', type=bool, default=True, help='')
    parser.add_argument('--mamba_dropout', type=float, default=0.8, help='')
    parser.add_argument('--layer_num', type=int, default=3, help='')
    parser.add_argument('--d_conv', type=int, default=4, help='')
    args = parser.parse_args()

    model = GCN_mamba_Net(144, 1, args, 15).to(device)
    hsi = torch.randn(64, 144, 13, 13).to(device) #B,C,H,W
    lidar = torch.randn(64, 1, 13, 13).to(device)

    flops, params = profile(model, inputs=(hsi, lidar))
    print(f"FLOPs: {flops / 1e6:.2f}M")

    print(f"Parameters: {params}")
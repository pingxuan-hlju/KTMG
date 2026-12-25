import torch
import torch.nn as nn
import time
import math
from functools import partial
from typing import Optional, Callable
from torch import Tensor
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
import torch.nn.init as init
try:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_
except (ImportError, RuntimeError, AttributeError):
    from models.compat import DropPath, to_2tuple, trunc_normal_
from models.dmambaf import VSS
# from networks_other_3D import init_weights

from models.KAN import KAN
# from models.emotion import pair_Fi_Ft
from models.grap import HAN
def init_weights(m, init_type='kaiming'):
    """
    Initializes weights of the given module.
    init_type: 'kaiming' or 'xavier'
    """
    if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Linear)):  # Check for convolutional or linear layers
        if init_type == 'kaiming':
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif init_type == 'xavier':
            nn.init.xavier_normal_(m.weight)
        else:
            raise ValueError(f"Unsupported init_type: {init_type}")

        if m.bias is not None:
            nn.init.constant_(m.bias, 0)  # Initialize biases to 0
    elif isinstance(m, nn.BatchNorm3d):
        nn.init.constant_(m.weight, 1)  # Initialize batchnorm weights to 1
        nn.init.constant_(m.bias, 0)  # Initialize batchnorm biases to 0

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass

# def init_weights(m, init_type='kaiming'):
#     """
#     Initializes weights of the given module.
#     init_type: 'kaiming' or 'xavier'
#     """
#     if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Linear)):  # Check for convolutional or linear layers
#         if init_type == 'kaiming':
#             nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#         elif init_type == 'xavier':
#             nn.init.xavier_normal_(m.weight)
#         else:
#             raise ValueError(f"Unsupported init_type: {init_type}")
#
#         if m.bias is not None:
#             nn.init.constant_(m.bias, 0)  # Initialize biases to 0
#     elif isinstance(m, nn.BatchNorm3d):
#         nn.init.constant_(m.weight, 1)  # Initialize batchnorm weights to 1
#         nn.init.constant_(m.bias, 0)  # Initialize batchnorm biases to 0


class Conv30(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv30, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 3,1,1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 3, 1, 1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )
        self.conv3 = nn.Sequential(nn.Conv3d(out_size, out_size, [3,3,3], [1,2,2], [0,0,0]),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        # print(outputs.shape)
        outputs = self.conv2(outputs)
        outputs = self.conv3(outputs)
        return outputs

# x = torch.randn(20, 3,27,50, 50).to("cuda")
# net = Conv30(3,16).to("cuda")
# x = net(x)
# print(x.shape)
class Conv31(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv31, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 3,1,1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 3, 1, 1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )
        self.conv3 = nn.Sequential(nn.Conv3d(out_size, out_size, [3,3,3], [2,1,2], [0,0,0]),
                                       nn.BatchccNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        outputs = self.conv3(outputs)
        return outputs

# x = torch.randn(20, 3,50,27, 50).to("cuda")
# net = Conv31(3,16).to("cuda")
# x = net(x)
# print(x.shape)
class Conv32(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv32, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 3,1,1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 3, 1, 1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )
        self.conv3 = nn.Sequential(nn.Conv3d(out_size, out_size, [3,3,3], [2,2,1], [0,0,0]),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        outputs = self.conv3(outputs)
        return outputs

# x = torch.randn(20, 3,50,50, 27).to("cuda")
# net = Conv32(3,16).to("cuda")
# x = net(x)
# print(x.shape)
class Conv3L(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv3L, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 3,1,1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       )
        self.maxv1 = nn.MaxPool3d(2)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        # print(outputs.shape)
        outputs = self.maxv1(outputs)
        return outputs



#以像素点为序列
class Conv3LL(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv3LL, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 3,1,1),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       # nn.Dropout3d(p=0.2)
                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 3, 1, 1),
                                   nn.BatchNorm3d(out_size),
                                   nn.ReLU(inplace=True),
                                   # nn.Dropout3d(p=0.2)
                                   )
        self.maxv1 = nn.MaxPool3d(2)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        # print(outputs.shape)
        outputs = self.maxv1(outputs)
        return outputs

class Conv3LL5(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv3LL5, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 5,1,2),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       # nn.Dropout3d(p=0.2)
                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 5, 1, 2),
                                   nn.BatchNorm3d(out_size),
                                   nn.ReLU(inplace=True),
                                   # nn.Dropout3d(p=0.2)
                                   )
        self.maxv1 = nn.MaxPool3d(2)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        # print(outputs.shape)
        outputs = self.maxv1(outputs)
        return outputs

class Conv3LL2(nn.Module):
    def __init__(self, in_size, out_size):
        super(Conv3LL2, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, 2,1,1  ),
                                       nn.BatchNorm3d(out_size),
                                       nn.ReLU(inplace=True),
                                       # nn.Dropout3d(p=0.2)
                                       )
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, 2, 1, 1),
                                   nn.BatchNorm3d(out_size),
                                   nn.ReLU(inplace=True),
                                   # nn.Dropout3d(p=0.2)
                                   )
        self.maxv1 = nn.MaxPool3d(2)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        # inputs = inputs.double()
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        # print(outputs.shape)
        outputs = self.maxv1(outputs)
        return outputs



# x = torch.randn(20, 128,3,3, 3).to("cuda")
# net = Conv3L(128,256).to("cuda")
# x = net(x)
# print(x.shape)



class Conv3DBlock(nn.Module):
    def __init__(self):
        super(Conv3DBlock, self).__init__()

        self.conv3LL0 = Conv3LL(1,16)
        self.conv3LL1 = Conv3LL(16,32)
        self.conv3LL2 = Conv3LL(32,64)
        self.conv3LL3 = Conv3LL(64,128)

    def forward(self, x):

        x = self.conv3LL0(x)
        x = self.conv3LL1(x)
        x = self.conv3LL2(x)
        x = self.conv3LL3(x)

        # return x,x1,x2
        return x

# x = torch.randn(20, 3,27,50, 50).to("cuda")
# net = Conv3DBlock().to("cuda")
# print(net(x).shape)

class Conv3DBlock2(nn.Module):
    def __init__(self):
        super(Conv3DBlock2, self).__init__()


        self.conv3LL0 = Conv3LL2(1,4)
        self.conv3LL1 = Conv3LL2(4,8)
        self.conv3LL2 = Conv3LL2(8,16)
        self.conv3LL3 = Conv3LL2(16,32)
        self.conv3LL4 = Conv3LL2(32,64)
        self.conv3LL5 = Conv3LL2(64, 128)
        self.conv3LL6 = nn.MaxPool3d([2,1,1])

    def forward(self, x):
        x = self.conv3LL0(x)
        # print(x.shape)
        x = self.conv3LL1(x)
        # print(x.shape)
        x = self.conv3LL2(x)
        # print(x.shape)
        x = self.conv3LL3(x)
        # print(x.shape)
        x = self.conv3LL4(x)
        # print(x.shape)
        x = self.conv3LL5(x)
        x = self.conv3LL6(x)
        # print(x.shape)

        # return x,x1,x2
        return x



class Conv3DBlock5(nn.Module):
    def __init__(self):
        super(Conv3DBlock5, self).__init__()


        self.conv3LL0 = Conv3LL5(1,16)
        self.conv3LL1 = Conv3LL5(16,32)
        self.conv3LL2 = Conv3LL(32,64)
        self.conv3LL3 = Conv3LL(64,128)

    def forward(self, x):
        x = self.conv3LL0(x)
        x = self.conv3LL1(x)
        x = self.conv3LL2(x)
        x = self.conv3LL3(x)

        # return x,x1,x2
        return x


class SliceExtractor(nn.Module):
    def __init__(self):
        super(SliceExtractor, self).__init__()

    def forward(self, x):
        # Assume x is of shape [batch_size, C3d, L, W, H]
        # Extract slices along different planes (coronal, sagittal, axial)
        coronal_slices = x.permute(0,1,2,3,4)  # Example slicing
        sagittal_slices = x.permute(0,1,3,2,4)
        axial_slices = x.permute(0,1,4,2,3)

        # Reshape slices to [3N, C3d, L, L] (concatenate slices)
        S = torch.cat([coronal_slices, sagittal_slices, axial_slices], dim=2)
        return S

# x = torch.randn(20, 3,27,50, 50).to("cuda")
# net = Conv3DBlock().to("cuda")
# x = net(x)
# print(x.shape)
# net1 = SliceExtractor().to("cuda")
# x = net1(x)
# print(x.shape)


# 定义2D CNN网络
class CNN2D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CNN2D, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, 1,1)
        self.pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)  # Flatten the output after pooling
        return x


# 定义MLP（多层感知机）投影层
class MLPProjection(nn.Module):
    def __init__(self, in_features, out_features):
        super(MLPProjection, self).__init__()
        self.fc1 = nn.Linear(in_features, in_features * 2)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(in_features * 2, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# 定义整个模型
class Model2D(nn.Module):
    def __init__(self, input_channels, cnn_out_channels, projection_dim):
        super(Model2D, self).__init__()
        # 2D CNN block
        self.cnn_block = CNN2D(input_channels, cnn_out_channels)
        # Non-linear projection layer (MLP)
        self.mlp_projection = MLPProjection(cnn_out_channels, projection_dim)

    def forward(self, x):
        x=x.permute(0,2,1,3,4)
        # Step 1: Apply the 2D CNN block and get K
        # 这里假设输入的形状是 (batch_size, 3N, C3d, L, L)
        batch_size = x.size(0)
        N = x.size(1) // 3  # 3N 是每个方向的切片数

        # Flatten 3N维度为 (batch_size * 3N, C3d, L, L)
        x = x.reshape(batch_size * 3 * N, -1, x.size(3), x.size(4))

        # 通过2D CNN处理
        K = self.cnn_block(x)  # Shape: (batch_size * 3N, C2d)

        # Step 2: Apply the non-linear projection and get T
        T = self.mlp_projection(K)  # Shape: (batch_size * 3N, d)

        # Step 3: Split tokens into coronal, sagittal, and axial slices
        Tcor = T[:batch_size * N, :]  # Coronal slice token
        Tsag = T[batch_size * N:2 * batch_size * N, :]  # Sagittal slice token
        Tax = T[2 * batch_size * N:, :]  # Axial slice token

        # Reshape为(batch_size, N, d)
        Tcor = Tcor.view(batch_size, N, -1)
        Tsag = Tsag.view(batch_size, N, -1)
        Tax = Tax.view(batch_size, N, -1)

        return Tcor, Tsag, Tax




# x = torch.randn(20, 3,27,50, 50).to("cuda")
# net = Conv3DBlock().to("cuda")
# x = net(x)
# print(x.shape)
# net1 = SliceExtractor().to("cuda")
# x = net1(x)
# print(x.shape)
# model = Model2D(16, 32, 16).to("cuda")
# X1,X2,X3 = model(x)
# print(X1.shape)
# print(X2.shape)
# print(X3.shape)

import torch
import torch.nn as nn
import torch.nn.functional as F




# def init_weights(m):
#     if isinstance(m, nn.Linear):
#         init.xavier_uniform_(m.weight)
#         if m.bias is not None:
#             m.bias.data.fill_(0.01)


# 定义Transformer块
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, hidden_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout,batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))
        mlp_output = self.mlp(x)
        x = self.norm2(x + self.dropout(mlp_output))
        return x

# 定义模型
class MultiPlaneTransformer(nn.Module):
    def __init__(self, num_planes, num_slices_per_plane, embed_dim, num_heads, hidden_dim, num_layers, num_classes, dropout=0.1):
        super(MultiPlaneTransformer, self).__init__()
        self.embed_dim = embed_dim
        self.num_planes = num_planes
        self.num_slices_per_plane = num_slices_per_plane
        self.num_layers = num_layers
        self.num_classes = num_classes

        # 已切片为序列
        self.pos_embedding = nn.Parameter(torch.randn(1,  4, embed_dim))

        #以像素点为序列
        # self.pos_embedding = nn.Parameter(torch.randn(1, 9, embed_dim))

        # 分类标记和分隔标记（使用特殊的嵌入层进行初始化）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.sep_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        init.xavier_uniform_(self.cls_token)  # Xavier 均匀初始化+
        init.xavier_uniform_(self.sep_token)  # Xavier 均匀初始化

        # Transformer编码器
        self.transformer_blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, hidden_dim, dropout) for _ in range(num_layers)])
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, image_slices1, image_slices2, image_slices3):
        # print(image_slices1.size())
        # 假设image_slices的形状为(batch_size, num_planes, num_slices_per_plane, features)
        batch_size, num_planes, features = image_slices1.shape



        cls_tokens = self.cls_token.expand(batch_size, 1, features)


        # 展平图像切片
        flat_slices1 = image_slices1.view(batch_size, -1, self.embed_dim)
        flat_slices2 = image_slices2.view(batch_size, -1, self.embed_dim)
        flat_slices3 = image_slices3.view(batch_size, -1, self.embed_dim)
        flat_slices1 = torch.cat([cls_tokens, flat_slices1], dim=1)
        # print(flat_slices1.shape)
        # flat_slices2 = torch.cat([seq_tokens, flat_slices2], dim=1)
        # flat_slices3 = torch.cat([seq_tokens, flat_slices3,seq_tokens], dim=1)

        flat_slices = torch.cat([flat_slices1,flat_slices2,flat_slices3], dim=1)

        flat_slices += self.pos_embedding[:, :( 4)]

        # # 生成平面ID
        # plane_ids = torch.arange(self.num_planes).unsqueeze(0).expand(batch_size, -1).to(
        #     flat_slices.device)  # [batch_size, num_planes]
        #
        # # 获取平面嵌入
        # plane_embeds = self.plane_embedding(plane_ids)  # [batch_size, num_planes, embed_dim]
        #
        # # 将平面嵌入加入到对应的平面切片位置
        # # 假设每个平面对应的切片在 flat_slices 中是连续的
        # for i in range(self.num_planes):
        #     start_idx = i * (self.num_planes + 1)+1  # 跳过CLS token
        #     end_idx = start_idx+ self.num_planes   # 包括SEQ token
        #     flat_slices[:, start_idx:end_idx, :] += plane_embeds[:, i, :].unsqueeze(1)


        # flat_slices = flat_slices.permute(1, 0, 2)

            # 通过 Transformer 编码器
        for block in self.transformer_blocks:
                flat_slices = block(flat_slices)

            # 分类头
        output = flat_slices[:, 0,:]  # CLS token 的输出
        # x = flat_slices.mean(dim=1)
        # output = self.classifier(output)




        #平均池化
        # token_representation,_ = flat_slices.max(dim=1)  # (batch_size, embed_dim）
        # # 分类头
        # output = self.classifier(token_representation)

        # return flat_slices

        return output


# 定义模型
class MultiPlaneTransformerL(nn.Module):
    def __init__(self, num_planes, num_slices_per_plane, embed_dim, num_heads, hidden_dim, num_layers, num_classes,
                 dropout=0.1):
        super(MultiPlaneTransformerL, self).__init__()
        self.embed_dim = embed_dim
        self.num_planes = num_planes
        self.num_slices_per_plane = num_slices_per_plane
        self.num_layers = num_layers
        self.num_classes = num_classes



        # 以像素点为序列
        self.pos_embedding = nn.Parameter(torch.randn(1, 9, embed_dim))

        # 分类标记和分隔标记（使用特殊的嵌入层进行初始化）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        init.xavier_uniform_(self.cls_token)  # Xavier 均匀初始化

        # Transformer编码器
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, hidden_dim, dropout) for _ in range(num_layers)])
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, image_slices):
        # print(image_slices1.size())
        # 假设image_slices的形状为(batch_size, num_planes, num_slices_per_plane, features)
        batch_size, num_planes, features = image_slices.shape

        cls_tokens = self.cls_token.expand(batch_size, 1, features)

        # 展平图像切片
        flat_slices = image_slices.view(batch_size, -1, self.embed_dim)
        # flat_slices = torch.cat([cls_tokens, flat_slices], dim=1)
        # print(flat_slices1.shape)
        # flat_slices2 = torch.cat([seq_tokens, flat_slices2], dim=1)
        # flat_slices3 = torch.cat([seq_tokens, flat_slices3,seq_tokens], dim=1)


        flat_slices += self.pos_embedding[:, :(9)]

        # # 生成平面ID
        # plane_ids = torch.arange(self.num_planes).unsqueeze(0).expand(batch_size, -1).to(
        #     flat_slices.device)  # [batch_size, num_planes]
        #
        # # 获取平面嵌入
        # plane_embeds = self.plane_embedding(plane_ids)  # [batch_size, num_planes, embed_dim]
        #
        # # 将平面嵌入加入到对应的平面切片位置
        # # 假设每个平面对应的切片在 flat_slices 中是连续的
        # for i in range(self.num_planes):
        #     start_idx = i * (self.num_planes + 1)+1  # 跳过CLS token
        #     end_idx = start_idx+ self.num_planes   # 包括SEQ token
        #     flat_slices[:, start_idx:end_idx, :] += plane_embeds[:, i, :].unsqueeze(1)

        # flat_slices = flat_slices.permute(1, 0, 2)

        # 通过 Transformer 编码器
        for block in self.transformer_blocks:
            flat_slices = block(flat_slices)

        # 分类头
        # output = flat_slices[:, 0, :]  # CLS token 的输出
        # output = flat_slices.mean(dim=1)
        output = flat_slices
        # output = self.classifier(output)

        return output


class MultiPlaneTransformerLL(nn.Module):
    def __init__(self, num_planes, num_slices_per_plane, embed_dim, num_heads, hidden_dim, num_layers, num_classes,
                 dropout=0.1):
        super(MultiPlaneTransformerLL, self).__init__()
        self.embed_dim = embed_dim
        self.num_planes = num_planes
        self.num_slices_per_plane = num_slices_per_plane
        self.num_layers = num_layers
        self.num_classes = num_classes



        # 以像素点为序列
        self.pos_embedding = nn.Parameter(torch.randn(1, 3, embed_dim))

        # 分类标记和分隔标记（使用特殊的嵌入层进行初始化）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        init.xavier_uniform_(self.cls_token)  # Xavier 均匀初始化

        # Transformer编码器
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, hidden_dim, dropout) for _ in range(num_layers)])
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, image_slices):
        # print(image_slices1.size())
        # 假设image_slices的形状为(batch_size, num_planes, num_slices_per_plane, features)
        batch_size, num_planes, features = image_slices.shape

        cls_tokens = self.cls_token.expand(batch_size, 1, features)

        # 展平图像切片
        flat_slices = image_slices.view(batch_size, -1, self.embed_dim)
        # flat_slices = torch.cat([cls_tokens, flat_slices], dim=1)
        # print(flat_slices1.shape)
        # flat_slices2 = torch.cat([seq_tokens, flat_slices2], dim=1)
        # flat_slices3 = torch.cat([seq_tokens, flat_slices3,seq_tokens], dim=1)


        flat_slices += self.pos_embedding[:, :(3)]

        # # 生成平面ID
        # plane_ids = torch.arange(self.num_planes).unsqueeze(0).expand(batch_size, -1).to(
        #     flat_slices.device)  # [batch_size, num_planes]
        #
        # # 获取平面嵌入
        # plane_embeds = self.plane_embedding(plane_ids)  # [batch_size, num_planes, embed_dim]
        #
        # # 将平面嵌入加入到对应的平面切片位置
        # # 假设每个平面对应的切片在 flat_slices 中是连续的
        # for i in range(self.num_planes):
        #     start_idx = i * (self.num_planes + 1)+1  # 跳过CLS token
        #     end_idx = start_idx+ self.num_planes   # 包括SEQ token
        #     flat_slices[:, start_idx:end_idx, :] += plane_embeds[:, i, :].unsqueeze(1)

        # flat_slices = flat_slices.permute(1, 0, 2)

        # 通过 Transformer 编码器
        for block in self.transformer_blocks:
            flat_slices = block(flat_slices)

        # 分类头
        # output = flat_slices[:, 0, :]  # CLS token 的输出
        # output = flat_slices.mean(dim=1)
        output = flat_slices
        # output = self.classifier(output)

        return output


class CrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads=8):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads  # 多头注意力的头数
        self.query_dim = query_dim  # 查询（Query）向量的维度
        self.key_dim = key_dim      # 键（Key）向量的维度
        self.value_dim = value_dim  # 值（Value）向量的维度

        # 对查询、键、值分别进行线性变换，映射到对应的维度
        self.query_proj = nn.Linear(128, query_dim)  # 输入维度256，输出query_dim
        self.key_proj = nn.Linear(78, key_dim)       # 输入维度34，输出key_dim
        self.value_proj = nn.Linear(78, value_dim)   # 输入维度34，输出value_dim

        # 输出投影
        self.out_proj = nn.Linear(value_dim, value_dim)

        # 缩放因子，用于计算点积注意力的规模
        self.scale = torch.sqrt(torch.FloatTensor([key_dim])).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    def forward(self, query, key, value, mask=None):
        """
        query: 查询张量，形状为 (batch_size, num_queries, query_dim)
        key: 键张量，形状为 (batch_size, num_keys, key_dim)
        value: 值张量，形状为 (batch_size, num_values, value_dim)
        mask: 可选的遮罩张量，形状为 (batch_size, num_keys)，0 表示填充的token
        """
        # 对查询、键、值进行线性变换
        query = self.query_proj(query)  # (batch_size, num_queries, query_dim)
        key = self.key_proj(key)        # (batch_size, num_keys, key_dim)
        value = self.value_proj(value)  # (batch_size, num_values, value_dim)

        # 将查询、键、值张量分成多个头（multi-head）
        query1 =query
        query1 = torch.unsqueeze(query1, 1)
        batch_size = query.size(0)
        query = query.view(batch_size, -1, self.num_heads, self.query_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_queries, head_dim)
        key = key.view(batch_size, -1, self.num_heads, self.key_dim // self.num_heads).transpose(1, 2)        # (batch_size, num_heads, num_keys, head_dim)
        value = value.view(batch_size, -1, self.num_heads, self.value_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_values, head_dim)

        # 计算缩放的点积注意力分数
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # (batch_size, num_heads, num_queries, num_keys)

        # 如果提供了mask，则将其应用于注意力分数，防止模型关注到填充的token
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # 使用softmax函数归一化注意力分数
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch_size, num_heads, num_queries, num_keys)

        # 根据注意力分数加权求和，得到上下文向量
        context = torch.matmul(attention_weights, value)  # (batch_size, num_heads, num_queries, head_dim)

        # 将多个头的输出拼接起来，然后通过输出投影得到最终结果
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * (self.value_dim // self.num_heads))  # (batch_size, num_queries, num_heads * head_dim)
        output = self.out_proj(context)  # (batch_size, num_queries, value_dim)
        # print(output.shape)
        # print(query1.shape)

        return output + query1  # 返回加上查询向量的结果


class CrossAttention0(nn.Module):
    def __init__(self, query_dim, key_dim, value_dim, num_heads=8):
        super(CrossAttention0, self).__init__()
        self.num_heads = num_heads  # 多头注意力的头数
        self.query_dim = query_dim  # 查询（Query）向量的维度
        self.key_dim = key_dim      # 键（Key）向量的维度
        self.value_dim = value_dim  # 值（Value）向量的维度

        # 对查询、键、值分别进行线性变换，映射到对应的维度
        self.query_proj = nn.Linear(78, query_dim)  # 输入维度256，输出query_dim
        self.key_proj = nn.Linear(128, key_dim)       # 输入维度34，输出key_dim
        self.value_proj = nn.Linear(128, value_dim)   # 输入维度34，输出value_dim

        # 输出投影
        self.out_proj = nn.Linear(value_dim, value_dim)

        # 缩放因子，用于计算点积注意力的规模
        self.scale = torch.sqrt(torch.FloatTensor([key_dim])).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    def forward(self, query, key, value, mask=None):
        """
        query: 查询张量，形状为 (batch_size, num_queries, query_dim)
        key: 键张量，形状为 (batch_size, num_keys, key_dim)
        value: 值张量，形状为 (batch_size, num_values, value_dim)
        mask: 可选的遮罩张量，形状为 (batch_size, num_keys)，0 表示填充的token
        """
        # 对查询、键、值进行线性变换
        query = self.query_proj(query)  # (batch_size, num_queries, query_dim)
        key = self.key_proj(key)        # (batch_size, num_keys, key_dim)
        value = self.value_proj(value)  # (batch_size, num_values, value_dim)
        # 将查询、键、值张量分成多个头（multi-head）
        query1 = query
        query1 = torch.unsqueeze(query1, 1)

        value1 = value
        value1 = torch.unsqueeze(value1, 1)

        # 将查询、键、值张量分成多个头（multi-head）
        query1 =query
        query1 = torch.unsqueeze(query1, 1)
        batch_size = query.size(0)
        query = query.view(batch_size, -1, self.num_heads, self.query_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_queries, head_dim)
        key = key.view(batch_size, -1, self.num_heads, self.key_dim // self.num_heads).transpose(1, 2)        # (batch_size, num_heads, num_keys, head_dim)
        value = value.view(batch_size, -1, self.num_heads, self.value_dim // self.num_heads).transpose(1, 2)  # (batch_size, num_heads, num_values, head_dim)

        # 计算缩放的点积注意力分数
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # (batch_size, num_heads, num_queries, num_keys)

        # 如果提供了mask，则将其应用于注意力分数，防止模型关注到填充的token
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float('-inf'))

        # 使用softmax函数归一化注意力分数
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch_size, num_heads, num_queries, num_keys)

        # 根据注意力分数加权求和，得到上下文向量
        context = torch.matmul(attention_weights, value)  # (batch_size, num_heads, num_queries, head_dim)

        # 将多个头的输出拼接起来，然后通过输出投影得到最终结果
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * (self.value_dim // self.num_heads))  # (batch_size, num_queries, num_heads * head_dim)
        output = self.out_proj(context)  # (batch_size, num_queries, value_dim)
        # print(output.shape)
        # print(query1.shape)

        return output + query1  # 返回加上查询向量的结果




class SimpleAttention(nn.Module):
    def __init__(self, input_dim, output_dim, r=8, layers=1):
        super().__init__()
        if input_dim != output_dim:
            raise ValueError("KAN output must equal clinical attention dimension")
        self.d, self.r = output_dim, r
        self.query = nn.ModuleList(nn.Linear(input_dim, output_dim*r, bias=False) for _ in range(layers))
        self.key = nn.ModuleList(nn.Linear(input_dim, output_dim*r, bias=False) for _ in range(layers))
        self.value = nn.ModuleList(nn.Linear(input_dim, output_dim, bias=False) for _ in range(layers))
        self.beta = nn.Parameter(torch.ones(()))

    def forward(self, x):
        h = x
        for q,k,v in zip(self.query,self.key,self.value):
            Q = q(h).reshape(-1,self.d,self.r)
            K = k(h).reshape(-1,self.d,self.r)
            A = (Q @ K.transpose(-1,-2) / self.r**0.5).softmax(-1)
            h = (A @ v(h).unsqueeze(-1)).squeeze(-1)
        return h + self.beta*x


def similarity_graph(input_tensor, k=30):
    """
    计算每个节点与其他节点之间的余弦相似度，并返回一个图矩阵。

    参数:
    - input_tensor (torch.Tensor): 输入的张量，形状为 [B, 116, 64]。
    - k (int): 选取每个节点与其他节点中最相似的 k 个节点。

    返回:
    - output_tensor (torch.Tensor): 图矩阵，形状为 [B, 116, 116]。
    """
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # 计算余弦相似度
    cos_sim_matrix = F.cosine_similarity(input_tensor.unsqueeze(2), input_tensor.unsqueeze(1), dim=3)


    # 选取每个节点与其他节点中最相似的 k 个节点
    top_k_sim = torch.topk(cos_sim_matrix, k=k, dim=2).values.to(device)

    # 构建图，结果矩阵 shape 为 [B, 116, 116]
    output_tensor = torch.zeros(input_tensor.size(0), 116, 116).to(device)

    for i in range(input_tensor.size(0)):  # 遍历每个批次
        for j in range(116):  # 遍历每个节点
            top_k_indices = torch.topk(cos_sim_matrix[i, j], k=k).indices
            output_tensor[i, j, top_k_indices] = top_k_sim[i, j]

    return output_tensor


# 2. 基于模态互补性的注意力机制
class ComplementarityAttention(nn.Module):
    def __init__(self, d=80, r=8):
        super().__init__()
        self.r = r
        self.U_ct = nn.Parameter(torch.empty(d,r))
        self.U_cli = nn.Parameter(torch.empty(d,r))
        nn.init.xavier_uniform_(self.U_ct)
        nn.init.xavier_uniform_(self.U_cli)
        self.alpha_ct = nn.Parameter(torch.ones(()))
        self.alpha_cli = nn.Parameter(torch.ones(()))
        self.fusion = nn.Linear(d*d,d,bias=False)

    def forward(self, Fi, Ft):
        M = ((Fi.unsqueeze(-1)*self.U_ct) @
             (Ft.unsqueeze(-1)*self.U_cli).transpose(-1,-2)) / self.r**0.5
        i = (M.softmax(-1) @ Ft.unsqueeze(-1)).squeeze(-1) + self.alpha_ct*Fi
        t = (M.transpose(-1,-2).softmax(-1) @ Fi.unsqueeze(-1)).squeeze(-1) + self.alpha_cli*Ft
        return self.fusion((i.unsqueeze(-1)*t.unsqueeze(-2)).flatten(1))



# 4. 双向 LSTM 网络
class BiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(BiLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, bidirectional=True, batch_first=True)

    def forward(self, P):
        # 输入到双向 LSTM 网络
        output, _ = self.lstm(P)
        return output


class M3T(nn.Module):
    def __init__(self, num_classes=2, cat_dim=64, num_dim=11, **kwargs):
        super().__init__()
        from models.grap import CategorySensitiveGCN
        self.cat_dim, self.num_dim = cat_dim, num_dim
        self.vss = VSS(num_classes)
        self.mulll = SlicePlaneTransformer()
        d, f = self.mulll.d, 64
        self.output_dim = d+f
        self.kan = KAN(layers_hidden=[cat_dim+num_dim,d,d])
        self.sim_attention = SimpleAttention(d,d)
        self.comattentioon = ComplementarityAttention(d)
        self.graph_pool = nn.AdaptiveAvgPool3d((3,6,6))
        self.ct_proj = nn.Linear(64,f,bias=False)
        self.cli_proj = nn.Linear(d,8*f)
        self.han = CategorySensitiveGCN(f=f)
        self.Wagg = nn.Parameter(torch.full((1,116),1/116))

    def forward(self, x, oneHot, num):
        if oneHot.shape[-1] != self.cat_dim or num.shape[-1] != self.num_dim:
            raise ValueError("Clinical feature dimensions do not match dataset configuration")
        _,a,c,s,x0 = self.vss(x,oneHot,num)
        kct = self.mulll((a,c,s))
        trel = self.kan(torch.cat((oneHot.float(),num.float()),dim=-1))
        tcli = self.sim_attention(trel)
        ct = self.ct_proj(self.graph_pool(x0).flatten(2).transpose(1,2))
        cli = self.cli_proj(tcli).reshape(x.shape[0],8,64)
        z = self.han(torch.cat((ct,cli),dim=1),ct.shape[1])
        zgra = (self.Wagg @ z).squeeze(1)
        phi = self.comattentioon(kct,tcli)
        return torch.cat((zgra,phi),dim=-1)

# x = torch.randn(20,1, 1,27,50, 50).to("cuda")
# t = torch.randn(20, 71).to("cuda")
# z = torch.randn(20, 7).to("cuda")
# net = M3T(2).to("cuda")
# x1=net(x,t,z)
# print(x1.shape)
# print(x2.shape)

class SlicePlaneTransformer(nn.Module):
    def __init__(self, channels=64, pos_dim=8, plane_dim=8, heads=8, layers=1):
        super().__init__()
        self.d = channels + pos_dim + plane_dim
        self.pos = nn.Linear(1,pos_dim)
        self.plane = nn.Embedding(3,plane_dim)
        self.attn = nn.ModuleList(nn.MultiheadAttention(self.d,heads,batch_first=True) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(self.d) for _ in range(layers))

    def forward(self, planes, return_attention=False):
        seq = []
        for i,x in enumerate(planes):
            b,n,_ = x.shape
            pos = torch.linspace(0,1,n,device=x.device,dtype=x.dtype).view(1,n,1)
            pe = self.pos(pos).expand(b,-1,-1)
            e = self.plane.weight[i].view(1,1,-1).expand(b,n,-1)
            seq.append(torch.cat((x,pe,e),dim=-1))
        x = torch.cat(seq,dim=1)
        weights = []
        for attn,norm in zip(self.attn,self.norm):
            y,w = attn(x,x,x,need_weights=return_attention,average_attn_weights=False)
            x = norm(x+y)
            if return_attention:
                weights.append(w)
        pooled = x.amax(dim=1)
        return (pooled,weights) if return_attention else pooled

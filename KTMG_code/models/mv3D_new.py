import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiViewTransformer(nn.Module):
    def __init__(self, num_classes, input_channels=3, num_views=1, depth=27, im_size=48, d_model=256, nhead=8, num_encoder_layers=6, num_decoder_layers=6):
        super(MultiViewTransformer, self).__init__()

        # 输入参数：num_classes：分类类别数，d_model：特征维度，nhead：注意力头数
        self.num_views = num_views
        self.input_channels = input_channels
        self.depth = depth
        self.im_size = im_size

        # 1. 输入处理层 (线性变换和嵌入)
        self.view_embedding = nn.Linear(im_size * im_size * input_channels, d_model)  # 从图像的平面变成 d_model 特征空间

        # 2. 位置编码 (Position Encoding) —— 因为我们有多个视图和切片，所以我们需要为输入添加位置编码
        self.pos_encoder = nn.Embedding(num_views * depth, d_model)  # 为每个位置添加一个位置编码

        # 3. Transformer 编码器
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_encoder_layers)

        # 4. Transformer 解码器
        self.decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=num_decoder_layers)

        # 5. 分类头部 (用于输出类别)
        self.fc_out = nn.Linear(d_model, num_classes)

    def forward(self, x,oneHot,num):
        # x: (batch_size, num_views, channels, depth, height, width)
        batch_size, num_views, channels, depth, height, width = x.shape

        # 1. 将每个视图的图像展平并嵌入为 d_model 维度的向量
        x_flat = x.reshape(batch_size, num_views * depth, channels * height * width)  # 展平为 (batch_size, num_views * depth, height * width * channels)
        x_embedded = self.view_embedding(x_flat)  # (batch_size, num_views * depth, d_model)

        # 2. 添加位置编码
        pos = torch.arange(0, num_views * depth).unsqueeze(0).repeat(batch_size, 1).to(x.device)  # (batch_size, num_views * depth)
        x_pos_encoded = x_embedded + self.pos_encoder(pos)  # 位置编码加入到嵌入特征中

        # 3. 使用 Transformer 编码器
        memory = self.transformer_encoder(x_pos_encoded.transpose(0, 1))  # (num_views * depth, batch_size, d_model)

        # 4. 使用 Transformer 解码器
        # 假设我们使用 `memory` 作为解码器的输入，和一个初始化的目标输入（可以是类别标签或其他）
        # 这里为了简化，我们使用与编码器相同的输入作为解码器的目标
        output = self.transformer_decoder(x_pos_encoded.transpose(0, 1), memory)

        # 5. 分类层（最终的输出）
        output = output.mean(dim=0)  # 将所有解码器的输出取平均
        logits = self.fc_out(output)  # 最终输出：类别数

        return logits


# # 示例：使用这个 Transformer 网络进行训练
#
# # 假设我们有以下输入：batch_size=20，3个视图，每个视图包含27个切片，尺寸为224x224的RGB图像
# batch_size = 20
# num_views = 3
# depth = 27
# im_size = 224
# input_channels = 3
# num_classes = 10  # 假设我们有10个类别
#
# # 随机生成输入数据
# x = torch.randn(batch_size, num_views, input_channels, depth, im_size, im_size)  # (20, 3, 3, 27, 224, 224)
#
# # 创建模型
# model = MultiViewTransformer(num_classes=num_classes, input_channels=input_channels, num_views=num_views, depth=depth, im_size=im_size)
#
# # 前向传播
# logits = model(x)
# print(logits.shape)  # 输出形状应该是 (batch_size, num_classes)，即 (20, 10)

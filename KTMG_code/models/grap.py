import torch
import torch.nn.functional as F
import torch
import torch.nn as nn

def create_adjacency_matrix_from_cosine_similarity(node_features, k=5):
    """
    使用余弦相似度来创建邻接矩阵，并选择每个节点与其他节点最相似的 k 个节点。

    参数:
    - node_features (torch.Tensor): 节点特征矩阵，形状为 [B, num_nodes, feature_dim]。
    - k (int): 每个节点选择最相似的 k 个节点。

    返回:
    - adj_matrix (torch.Tensor): 形状为 [B, num_nodes, num_nodes] 的邻接矩阵。
    """
    batch_size, num_nodes, feature_dim = node_features.shape

    # 计算余弦相似度
    cos_sim_matrix = F.cosine_similarity(
        node_features.unsqueeze(2),  # [B, num_nodes, 1, feature_dim]
        node_features.unsqueeze(1),  # [B, 1, num_nodes, feature_dim]
        dim=-1  # 在特征维度上计算余弦相似度
    )  # 输出的形状是 [B, num_nodes, num_nodes]

    # 选取每个节点与其他节点最相似的 k 个节点
    top_k_sim_values, top_k_sim_indices = torch.topk(cos_sim_matrix, k=k, dim=-1, largest=True, sorted=False)

    # 创建邻接矩阵，初始化为零
    adj_matrix = torch.zeros(batch_size, num_nodes, num_nodes).to(node_features.device)

    # 根据选出的 top K 相似度值构建邻接矩阵
    for i in range(batch_size):
        for j in range(num_nodes):
            # 获取最相似的 k 个节点的索引
            indices = top_k_sim_indices[i, j]
            # 将邻接矩阵对应位置设为对应的相似度值
            adj_matrix[i, j, indices] = top_k_sim_values[i, j]

    return adj_matrix


def create_adjacency_matrices_with_similarity(num_nodes_type_1, num_nodes_type_2, batch_size, node_features, k=5):
    """
    创建三个邻接矩阵：一个表示 Type 1 节点和 Type 2 节点之间的连接，
    另一个表示 Type 1 节点之间的连接，另一个表示 Type 2 节点之间的连接，
    并利用余弦相似度选择每个节点的 K 个最相似节点。

    参数:
    - num_nodes_type_1 (int): Type 1 节点数量
    - num_nodes_type_2 (int): Type 2 节点数量
    - batch_size (int): 批次大小
    - node_features (torch.Tensor): 节点特征，形状为 [B, num_nodes, feature_dim]
    - k (int): 每个节点选择最相似的 k 个节点

    返回:
    - adj_list (list): 包含三个邻接矩阵的列表
    """
    # 基于余弦相似度生成邻接矩阵
    adj_matrix_type_A = create_adjacency_matrix_from_cosine_similarity(node_features, k)  # Type 1 和 Type 2 之间的连接
    adj_matrix_type_B = create_adjacency_matrix_from_cosine_similarity(node_features[:, :num_nodes_type_1, :],
                                                                       k)  # Type 1 节点之间的连接
    # adj_matrix_type_C = create_adjacency_matrix_from_cosine_similarity(node_features[:, num_nodes_type_1:, :],
    #                                                                    k)  # Type 2 节点之间的连接

    adj_list = [adj_matrix_type_A, adj_matrix_type_B]

    return adj_list


class GraphAttentionLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.6, alpha=0.2):
        """
        图注意力层，基于邻接矩阵聚合节点特征。

        参数:
        - input_dim (int): 输入特征的维度
        - output_dim (int): 输出特征的维度
        - dropout (float): Dropout比率
        - alpha (float): LeakyReLU的负斜率
        """
        super(GraphAttentionLayer, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.alpha = alpha

        self.W = nn.Parameter(torch.zeros(input_dim, output_dim))  # 特征变换矩阵
        self.a = nn.Parameter(torch.zeros(2 * output_dim, 1))  # Attention 权重矩阵
        self.dropout_layer = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

        nn.init.xavier_uniform_(self.W.data, gain=1.0)
        nn.init.xavier_uniform_(self.a.data, gain=1.0)

    def forward(self, node_features, adj_matrix):
        """
        前向传播，计算节点的聚合特征。

        参数:
        - node_features (torch.Tensor): 节点特征，形状为 [B, num_nodes, feature_dim]
        - adj_matrix (torch.Tensor): 邻接矩阵，形状为 [B, num_nodes, num_nodes]

        返回:
        - aggregated_features (torch.Tensor): 聚合后的节点特征，形状为 [B, num_nodes, output_dim]
        """
        batch_size, num_nodes, feature_dim = node_features.shape

        # 线性变换
        h = torch.matmul(node_features, self.W)  # [B, num_nodes, output_dim]

        # 计算注意力系数
        attention = self.compute_attention(h, adj_matrix)

        # 聚合特征
        aggregated_features = torch.matmul(attention, h)  # [B, num_nodes, output_dim]

        return aggregated_features

    def compute_attention(self, h, adj_matrix):
        """
        计算注意力系数。

        参数:
        - h (torch.Tensor): 节点特征变换后的结果，形状为 [B, num_nodes, output_dim]
        - adj_matrix (torch.Tensor): 邻接矩阵，形状为 [B, num_nodes, num_nodes]

        返回:
        - attention (torch.Tensor): 注意力系数，形状为 [B, num_nodes, num_nodes]
        """
        batch_size, num_nodes, output_dim = h.shape

        # 计算节点对之间的注意力得分
        a_input = torch.cat([h.unsqueeze(2).expand(-1, -1, num_nodes, -1),
                             h.unsqueeze(1).expand(-1, num_nodes, -1, -1)],
                            dim=-1)  # [B, num_nodes, num_nodes, 2*output_dim]

        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(-1))  # [B, num_nodes, num_nodes]

        # 根据邻接矩阵选择有效的注意力系数
        attention = torch.where(adj_matrix > 0, e, torch.full_like(e, float('-inf')))  # [B, num_nodes, num_nodes]
        attention = F.softmax(attention, dim=-1)  # [B, num_nodes, num_nodes]

        return attention


class HAN(nn.Module):
    def __init__(self, input_dim, output_dim, num_nodes_type_1, num_nodes_type_2, k=5):
        """
        Heterogeneous Attention Network (HAN)，用于聚合同类型节点和不同类型节点的特征。

        参数:
        - input_dim (int): 输入特征的维度
        - output_dim (int): 输出特征的维度
        - num_nodes_type_1 (int): Type 1 节点数量
        - num_nodes_type_2 (int): Type 2 节点数量
        - k (int): 每个节点选择最相似的 k 个节点
        """
        super(HAN, self).__init__()
        self.num_nodes_type_1 = num_nodes_type_1
        self.num_nodes_type_2 = num_nodes_type_2
        self.k = k

        # 创建图注意力层
        self.gat_layer_A = GraphAttentionLayer(input_dim, output_dim)
        self.gat_layer_B = GraphAttentionLayer(input_dim, output_dim)
        self.weight_A = nn.Parameter(torch.ones(1))  # 对 aggregated_features_type_A 的权重
        self.weight_B = nn.Parameter(torch.ones(1))  # 对 aggregated_features 的权重

    def forward(self, node_features):
        """
        前向传播，计算聚合后的节点特征。

        参数:
        - node_features (torch.Tensor): 节点特征，形状为 [B, num_nodes, feature_dim]

        返回:
        - aggregated_features (torch.Tensor): 聚合后的节点特征，形状为 [B, num_nodes, output_dim]
        """
        # 获取邻接矩阵
        adj_list = create_adjacency_matrices_with_similarity(
            self.num_nodes_type_1, self.num_nodes_type_2, node_features.shape[0], node_features, self.k
        )

        adj_matrix_type_A, adj_matrix_type_B = adj_list

        # 聚合同类型节点特征
        aggregated_features_type_A = self.gat_layer_A(node_features, adj_matrix_type_A)
        aggregated_features_type_B = self.gat_layer_B(node_features[:, :self.num_nodes_type_1, :], adj_matrix_type_B)
        aggregated_features_type_C = node_features[:, self.num_nodes_type_1:, :]


        # 合并不同类型节点的聚合特征
        aggregated_features = torch.cat([aggregated_features_type_B, aggregated_features_type_C], dim=1)

        weights = F.softmax(torch.stack([self.weight_A, self.weight_B]), dim=0)

        # 根据softmax结果进行加权融合
        # weighted_A = aggregated_features_type_A * weights[0]
        # weighted_B = aggregated_features * weights[1]
        #
        # # 融合加权后的特征
        # aggregated_features = weighted_A + weighted_B
        aggregated_features = aggregated_features_type_A
        return aggregated_features


# batch_size = 20
# num_nodes_type_1 = 108  # Type 1 节点数量
# num_nodes_type_2 = 8  # Type 2 节点数量
# num_nodes = num_nodes_type_1 + num_nodes_type_2
# feature_dim = 64  # 特征维度
# output_dim = 64  # 输出特征的维度
# k = 30  # 每个节点选择最相似的k个节点
#
# # 创建一个示例的节点特征矩阵，形状为 [B, num_nodes, feature_dim]
# node_features = torch.randn(batch_size, num_nodes, feature_dim)
#
#
# # 使用 HAN 模型进行特征聚合
# han_model = HAN(input_dim=feature_dim, output_dim=output_dim, num_nodes_type_1=num_nodes_type_1, num_nodes_type_2=num_nodes_type_2, k=k)
#
# # 计算聚合后的节点特征
# aggregated_features = han_model(node_features)
#
# # 打印聚合后的节点特征
# print("\nAggregated Node Features:")
# print(aggregated_features.shape)

class CategorySensitiveGCN(nn.Module):
    """Node ordering: CT, then clinical."""
    def __init__(self, f=64, category_dim=8, layers=2):
        super().__init__()
        self.category = nn.Parameter(torch.randn(2, category_dim) * 0.02)
        self.layers = nn.ModuleList(nn.Linear(f+category_dim, f, bias=False) for _ in range(layers))

    def adjacency(self, z):
        norms = z.norm(dim=-1)
        a = ((z @ z.transpose(-1,-2)) /
             (norms.unsqueeze(-1)*norms.unsqueeze(-2)).clamp_min(1e-8)).clamp_min(0)
        eye = torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
        a = a * (1-eye) + eye
        inv = a.sum(-1).rsqrt()
        return a, inv.unsqueeze(-1)*a*inv.unsqueeze(-2)

    def forward(self, z, n_ct):
        a, norm = self.adjacency(z)
        ids = torch.arange(z.shape[1], device=z.device).ge(n_ct).long()
        e = self.category[ids].unsqueeze(0).expand(z.shape[0], -1, -1)
        for layer in self.layers:
            z = F.relu(layer(norm @ torch.cat((z,e), dim=-1)))
        return z

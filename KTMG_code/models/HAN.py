import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# 定义节点级注意力（Node-level Attention），支持不同类型的节点
class NodeAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(NodeAttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features * 2, out_features),  # 将节点对的特征拼接后进行线性变换
            nn.ReLU(),
            nn.Linear(out_features, 1)  # 得到每个邻居节点的权重
        )

    def forward(self, h_i, h_j):
        # 拼接节点i和节点j的特征
        concat = torch.cat([h_i, h_j], dim=-1)
        return self.attention(concat)


# 定义节点级注意力聚合层
class NodeLevelAttention(nn.Module):
    def __init__(self, in_features, out_features, heads=1):
        super(NodeLevelAttention, self).__init__()
        self.heads = heads
        self.attention_layers = nn.ModuleList(
            [NodeAttentionLayer(in_features, out_features) for _ in range(heads)]
        )

    def forward(self, h_i, neighbors):
        attention_weights = []
        for i in range(self.heads):
            # 计算每个邻居的注意力权重
            attention_scores = torch.stack([self.attention_layers[i](h_i, h_j) for h_j in neighbors], dim=0)
            attention_weights.append(attention_scores)
        attention_weights = torch.cat(attention_weights, dim=1)
        attention_weights = F.softmax(attention_weights, dim=0)  # 归一化

        # 对邻居节点的特征进行加权聚合
        aggregated = torch.sum(attention_weights * neighbors, dim=0)
        return aggregated


class SemanticAttentionLayer(nn.Module):
    def __init__(self, in_features, num_paths):
        super(SemanticAttentionLayer, self).__init__()
        self.num_paths = num_paths
        self.q = nn.Parameter(torch.Tensor(in_features))  # 语义级注意力的权重
        self.W = nn.Parameter(torch.Tensor(in_features, in_features))  # 转换矩阵，改为 in_features x in_features
        self.b = nn.Parameter(torch.Tensor(in_features))

        # 初始化参数
        nn.init.normal_(self.q, mean=0.0, std=0.01)  # 使用正态分布初始化q
        nn.init.xavier_uniform_(self.W)
        nn.init.zeros_(self.b)

    def forward(self, node_embeddings):
        # 计算每条元路径的重要性
        batch_size, num_nodes, feature_size = node_embeddings.size()  # 获取批次、节点数和特征维度
        path_importance = []

        for z_i in node_embeddings:
            importance_score = torch.matmul(z_i, self.W) + self.b
            importance_score = torch.tanh(importance_score)
            importance_score = torch.matmul(importance_score, self.q)
            path_importance.append(importance_score)


        path_importance = torch.stack(path_importance, dim=0)  # [num_paths, batch_size, num_nodes]
        print(path_importance.shape)
        path_importance = path_importance.permute(1, 2, 0)  # 调整为 [batch_size, num_nodes, num_paths]

        # 归一化重要性得分
        path_importance = F.softmax(path_importance, dim=-1)

        # 对所有元路径的嵌入进行加权
        final_embedding = torch.sum(path_importance * node_embeddings, dim=-1)
        return final_embedding


class HAN(nn.Module):
    def __init__(self, in_features, out_features, num_paths, node_types, heads=1):
        super(HAN, self).__init__()
        self.node_types = node_types  # 用于区分不同类型的节点
        self.node_attention = NodeLevelAttention(in_features, out_features, heads)
        self.semantic_attention = SemanticAttentionLayer(out_features, num_paths)
        self.fc = nn.Linear(out_features, 1)  # 输出层，用于节点分类任务

    def forward(self, node_embeddings, neighbors_list, node_type_mask):
        batch_size = node_embeddings.size(0)  # 获取批次大小
        aggregated_embeddings = []

        # 遍历每个批次的节点，并聚合其邻居节点信息
        for b in range(batch_size):
            batch_node_embeddings = node_embeddings[b]  # 当前批次的节点嵌入
            batch_neighbors_list = neighbors_list[b]  # 当前批次的邻居节点
            batch_node_type_mask = node_type_mask[b]  # 当前批次的节点类型掩码（注意这里是二维的）

            batch_aggregated_embeddings = []

            for i, h_i in enumerate(batch_node_embeddings):
                neighbors = batch_neighbors_list[i]
                node_type = batch_node_type_mask[i]  # 获取当前节点类型（a 或 b）

                # 针对不同节点类型，可能需要应用不同的处理方式
                if node_type == 'a':
                    # 对于a类型节点的处理方式
                    aggregated_embedding = self.node_attention(h_i, neighbors)
                elif node_type == 'b':
                    # 对于b类型节点的处理方式
                    aggregated_embedding = self.node_attention(h_i, neighbors)
                else:
                    aggregated_embedding = self.node_attention(h_i, neighbors)

                print(aggregated_embedding.shape)

                batch_aggregated_embeddings.append(aggregated_embedding)


            # print(batch_aggregated_embeddings.size())

            aggregated_embeddings.append(torch.stack(batch_aggregated_embeddings, dim=0))

        aggregated_embeddings = torch.stack(aggregated_embeddings, dim=0)

        # 语义级注意力
        final_embedding = self.semantic_attention(aggregated_embeddings)

        # 最后的分类
        output = self.fc(final_embedding)
        return output

# 训练过程
def train(model, data, optimizer, criterion):
    model.train()
    optimizer.zero_grad()
    node_embeddings, neighbors_list, labels, node_type_mask = data
    output = model(node_embeddings, neighbors_list, node_type_mask)
    loss = criterion(output, labels)
    loss.backward()
    optimizer.step()
    return loss.item()


# 测试过程
def test(model, data):
    model.eval()
    node_embeddings, neighbors_list, labels, node_type_mask = data
    with torch.no_grad():
        output = model(node_embeddings, neighbors_list, node_type_mask)
        predicted = (output > 0).float()  # 预测结果为0或1
        accuracy = (predicted == labels).float().mean().item()
    return accuracy


# 假设我们有以下的数据
node_embeddings = torch.randn(20, 109, 64)  # 20个批次，每个批次109个节点，每个节点64维特征
neighbors_list = [torch.randn(109, 5, 64) for _ in range(20)]  # 每个批次每个节点有5个邻居节点
labels = torch.randint(0, 2, (20, 109, 1)).float()  # 假设是二分类任务

# 修正：生成每个批次的节点类型掩码
node_type_mask = [['a'] * 108 + ['b'] for _ in range(20)]  # 20个批次，每个批次108个a类型节点，1个b类型节点

# 确保node_type_mask的大小正确
assert len(node_type_mask) == 20, f"node_type_mask的批次数应为20, 但是是{len(node_type_mask)}"
assert len(node_type_mask[0]) == 109, f"每个批次的节点数量应为109, 但是是{len(node_type_mask[0])}"

# 创建模型
model = HAN(in_features=64, out_features=64, num_paths=2, node_types=['a', 'b'])
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCEWithLogitsLoss()
print("node_type_mask:", node_type_mask)
print("node_type_mask shape:", len(node_type_mask), len(node_type_mask[0]))
# 训练和测试
for epoch in range(100):
    loss = train(model, (node_embeddings, neighbors_list, labels, node_type_mask), optimizer, criterion)
    if epoch % 10 == 0:
        accuracy = test(model, (node_embeddings, neighbors_list, labels, node_type_mask))
        print(f"Epoch {epoch}, Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
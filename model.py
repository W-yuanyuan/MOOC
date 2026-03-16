# model.py
import torch
import torch.nn as nn


class LLM_Enhanced_NCF(nn.Module):
    """
    大模型增强的神经协同过滤推荐网络
    """

    def __init__(self, num_users, num_items, embed_dim=64, llm_dim=768):
        super(LLM_Enhanced_NCF, self).__init__()
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)

        fusion_dim = embed_dim + embed_dim + llm_dim

        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user_id, item_id, llm_emb):
        u_emb = self.user_embedding(user_id)
        i_emb = self.item_embedding(item_id)
        fused_vector = torch.cat([u_emb, i_emb, llm_emb], dim=-1)
        return self.mlp(fused_vector).squeeze()
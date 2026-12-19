import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
        self.proj_2 = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        x = F.relu(x)
        x = self.proj_2(x)
        return x


class MLP_Conv(nn.Module):
    def __init__(self, input_dim=768, embed_dim=768, **kwargs):
        super(MLP_Conv, self).__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.linears = MLP(input_dim=self.input_dim, embed_dim=self.embed_dim)
        self.conv = nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1)
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x):
        n, _, h, w = x.shape
        x = (
            self.linears(x.float())
            .permute(0, 2, 1)
            .reshape(n, -1, x.shape[2], x.shape[3])
        )
        x = self.conv(x)
        x = self.dropout(x)
        return x

import torch
import torch.nn as nn
import torch.nn.functional as F


class SigmoidMultiheadAttention(nn.Module):
    """Multi-head attention with independent sigmoid gates."""

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True, batch_first=True):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.batch_first = batch_first
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, key_padding_mask=None,
                need_weights=True, attn_mask=None):
        if not self.batch_first:
            query, key, value = (tensor.transpose(0, 1) for tensor in (query, key, value))
        batch_size = query.shape[0]
        q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )
        weights = self.dropout(torch.sigmoid(scores))
        output = (weights @ v).transpose(1, 2).reshape(batch_size, -1, self.embed_dim)
        output = self.out_proj(output)
        if not self.batch_first:
            output = output.transpose(0, 1)
        return output, weights.mean(dim=1) if need_weights else None


class TransformerModel(nn.Module):
    def __init__(self, input_dim, num_heads):
        super().__init__()
        self.self_attn = SigmoidMultiheadAttention(
            input_dim, num_heads, batch_first=True
        )

    def forward(self, x, return_attn=False):
        output, weights = self.self_attn(x, x, x, need_weights=return_attn)
        return (output, weights) if return_attn else output


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        A_hat = adj + torch.eye(adj.size(0), device=adj.device)
        D_hat = torch.diag(torch.sum(A_hat, dim=1))
        D_inv_sqrt = torch.linalg.inv(torch.sqrt(D_hat))
        A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt

        x = A_norm @ x
        return self.linear(x)

class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.gcn1 = GCNLayer(in_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, out_dim)

    def forward(self, x, adj):
        x = F.relu(self.gcn1(x, adj))
        x = self.gcn2(x, adj)
        return x
    

class VisualPrimitiveSpace(nn.Module):
    def __init__(self, num_vps_bases=256, vps_base_dim=768, beta=0.25):
        super(VisualPrimitiveSpace, self).__init__()
        self.num_vps_bases = num_vps_bases
        self.vps_base_dim = vps_base_dim
        self.beta = beta
        self.last_indices = None
        self.space_bases = nn.Parameter(torch.randn(num_vps_bases, vps_base_dim))
        nn.init.orthogonal_(self.space_bases)

    def forward(self, img_features):
        vps_base_dim = img_features.shape[-1]
        img_features_flattened = img_features.reshape(-1, vps_base_dim)

        d = torch.sum(img_features_flattened**2, dim=1, keepdim=True) + \
            torch.sum(self.space_bases**2, dim=1) - \
            2*(torch.matmul(img_features_flattened, self.space_bases.t()))
        
        min_base_indices = torch.argmin(d, dim=1)
        self.last_indices = min_base_indices.detach().cpu()
        img_features_q = F.embedding(min_base_indices, self.space_bases).reshape(img_features.shape)

        commit_loss = torch.mean((img_features_q - img_features.detach())**2)
        img_features_q = img_features + (img_features_q - img_features).detach()

        return img_features_q, commit_loss
    

class PrimitiveFusionLayer(nn.Module):
    def __init__(self, dim_feedforward=768):
        super().__init__()
        self.proj = nn.Linear(dim_feedforward * 2, dim_feedforward)

    def forward(self, img_features_q, img_features):
        return self.proj(torch.cat([img_features_q, img_features], dim=-1))


class FACTNet(nn.Module):
    def __init__(self, num_classes, dim_feedforward=512,
                 backbone=None, text_tokens=None, corr_matrix=None, num_vps_bases=256,
                 backbone_dim=2048, beta=0.25, tau=0.5):
        super(FACTNet, self).__init__()
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.num_classes = num_classes
        self.tau = tau
        self.dim_feedforward = dim_feedforward
        self.corr_matrix = corr_matrix
        self.vps = VisualPrimitiveSpace(num_vps_bases=num_vps_bases, vps_base_dim=dim_feedforward, beta=beta)
        self.fusion_layer = PrimitiveFusionLayer(dim_feedforward)
        self.backbone = backbone
        self.transformer = TransformerModel(dim_feedforward, num_heads=4)
        self.class_tokens = nn.Parameter(torch.randn(num_classes, dim_feedforward))
        self.class_emb = torch.nn.Embedding(num_classes, dim_feedforward)

        self.text_proj = nn.Linear(512, dim_feedforward)

        self.GCN = GCN(
            in_dim=dim_feedforward,
            hidden_dim=dim_feedforward,
            out_dim=dim_feedforward,
        )

        self.proj = nn.Linear(backbone_dim, dim_feedforward)

        self.text_tokens = text_tokens

    def logits(self, image):
        if isinstance(image, tuple):
            left_img, right_img = image
            left_features = self.backbone(left_img)
            right_features = self.backbone(right_img)

            B, D, H, W = left_features.shape
            left_features = left_features.view(B, D, H*W)
            right_features = right_features.view(B, D, H*W)

            features = torch.cat([left_features, right_features], dim=-1).transpose(1, 2)
            features = self.proj(features)
        else:
            features = self.backbone(image)
            B, D, H, W = features.shape
            features = features.view(B, D, H*W)
            features = features.transpose(1, 2)
            features = self.proj(features)

        B, T, D = features.shape
        
        txt_feat = self.text_proj(self.text_tokens.unsqueeze(0).expand(B, -1, -1))
        txt_feat = self.GCN(txt_feat, adj=self.corr_matrix)
        
        return features, txt_feat


    def forward(self, image, return_attn=False):
        img_features, txt_features = self.logits(image)
        C = txt_features.shape[1]
        B, T, D = img_features.shape

        img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        img_features_q, commit_loss = self.vps(img_features)
        img_features_v = self.fusion_layer(img_features_q, img_features)

        class_indices = torch.arange(C, device=img_features.device).unsqueeze(0)
        cls_tk = (
            self.class_tokens.unsqueeze(0).expand(B, -1, -1)
            + self.class_emb(class_indices)
        )
        img_features_v = torch.cat([cls_tk, img_features_v], dim=1)

        if return_attn:
            img_features_v, attn_weights = self.transformer(img_features_v, return_attn=True)
        else:
            img_features_v = self.transformer(img_features_v)
            attn_weights = None

        visual_evidence = img_features_v[:, :C, :]

        visual_evidence = visual_evidence / visual_evidence.norm(dim=-1, keepdim=True)
        anchor = txt_features

        squared_distance = ((visual_evidence - anchor) ** 2).sum(dim=-1)
        membership = torch.exp(-squared_distance / self.tau)
        
        if return_attn:
            return membership, commit_loss, attn_weights
        return membership, commit_loss

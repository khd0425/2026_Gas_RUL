import torch
import torch.nn as nn
import torch.nn.functional as F

class CBAM(nn.Module):
    """결함 픽셀(균열 선단, 가스 기점)에 가중치를 집중하는 Channel + Spatial Attention"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x * self.channel_att(x)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_weight = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        return x * spatial_weight

class VisualDefectEncoder(nn.Module):
    """PAUT 및 OGI 영상의 공간적 결함 특징 추출용 CNN + CBAM 백본"""
    def __init__(self, in_channels=1, embed_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            CBAM(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            CBAM(64),
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )

    def forward(self, x):
        # x: (B * T, C, H, W) -> (B * T, embed_dim)
        return self.net(x).flatten(1)

class CrossModalGatedFusion(nn.Module):
    """열화 단계(초기 균열 vs 후기 가스 누출)에 따라 모달리티 가중치를 동적 제어"""
    def __init__(self, embed_dim=64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 3),
            nn.Softmax(dim=-1)
        )
        self.proj = nn.Linear(embed_dim * 3, embed_dim * 2)

    def forward(self, f_paut, f_ogi, f_temp):
        concat = torch.cat([f_paut, f_ogi, f_temp], dim=-1)
        weights = self.gate(concat)  # (B, T, 3)
        weighted = torch.cat([
            f_paut * weights[..., 0:1],
            f_ogi * weights[..., 1:2],
            f_temp * weights[..., 2:3]
        ], dim=-1)
        return self.proj(weighted), weights

class MCATRULModel(nn.Module):
    """
    Multimodal Cross-Attention CNN-Transformer for RUL Prediction
    입력: PAUT 시퀀스 (B, T, 1, H, W), OGI 시퀀스 (B, T, 2, H, W), 온도 시계열 (B, T, 2)
    """
    def __init__(self, embed_dim=64, num_heads=4, num_layers=2):
        super().__init__()
        self.paut_encoder = VisualDefectEncoder(in_channels=1, embed_dim=embed_dim)
        self.ogi_encoder = VisualDefectEncoder(in_channels=2, embed_dim=embed_dim)  # 원본 + 차분 프레임
        self.temp_encoder = nn.Sequential(
            nn.Linear(2, 32),  # [temp_c, delta_t]
            nn.GELU(),
            nn.Linear(32, embed_dim),
            nn.LayerNorm(embed_dim)
        )

        self.fusion = CrossModalGatedFusion(embed_dim=embed_dim)
        d_model = embed_dim * 2

        self.pos_embedding = nn.Parameter(torch.randn(1, 128, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # RUL 점 추정 및 불확실성(Aleatoric Uncertainty) 동시 예측 헤드
        self.rul_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 2)  # [predicted_rul, log_var]
        )

    def forward(self, paut_seq, ogi_seq, temp_seq):
        B, T, C_p, H, W = paut_seq.shape
        _, _, C_o, _, _ = ogi_seq.shape

        f_paut = self.paut_encoder(paut_seq.view(B * T, C_p, H, W)).view(B, T, -1)
        f_ogi = self.ogi_encoder(ogi_seq.view(B * T, C_o, H, W)).view(B, T, -1)
        f_temp = self.temp_encoder(temp_seq)

        fused, modal_weights = self.fusion(f_paut, f_ogi, f_temp)
        fused = fused + self.pos_embedding[:, :T, :]

        # 미래 정보 누수 방지를 위한 Causal Mask 적용
        causal_mask = torch.triu(torch.ones(T, T, device=fused.device) * float('-inf'), diagonal=1)
        temporal_feat = self.transformer(fused, mask=causal_mask)

        out = self.rul_head(temporal_feat[:, -1, :])  # 현재 시점의 RUL 예측
        pred_rul = F.softplus(out[:, 0])
        log_var = out[:, 1]
        return pred_rul, log_var, modal_weights
    
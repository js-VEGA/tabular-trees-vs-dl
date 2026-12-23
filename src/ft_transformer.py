"""FT-Transformer (Gorishniy et al., 2021), 수치 feature 전용. 통과 기준: python -m unittest tests.test_ft_transformer

FeatureTokenizer와 MultiheadAttention은 직접 구현하는 부분이다 (CLAUDE.md, 결정 0002).
nn.Module 은 C++의 추상 베이스 클래스처럼 상속해서 쓰고, 객체를 함수처럼 부르면 forward가 실행된다.
"""
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FeatureTokenizer(nn.Module):
    """수치 feature 하나를 길이 d_token 벡터 하나로 바꾼다."""

    def __init__(self, n_features: int, d_token: int):
        """
        만들 속성 (테스트가 이 이름을 쓴다)
          self.weight : nn.Parameter, (n_features, d_token)
          self.bias   : nn.Parameter, (n_features, d_token)
        초기화는 0이 아닌 작은 난수 (논문은 균등분포, 범위 1/sqrt(d_token)).
        """
        super().__init__()
        raise NotImplementedError("직접 구현")

    def forward(self, x: Tensor) -> Tensor:
        """
        x    : (B, n_features)
        출력 : (B, n_features, d_token). j번째 토큰 = x[:, j] * weight[j] + bias[j]
        """
        raise NotImplementedError("직접 구현")


class MultiheadAttention(nn.Module):
    """scaled dot-product self-attention (head 여러 개). nn.MultiheadAttention은 쓰지 않는다."""

    def __init__(self, d_token: int, n_heads: int, dropout: float):
        """
        만들 속성 (테스트가 이 이름을 쓴다)
          self.q, self.k, self.v, self.out : nn.Linear(d_token, d_token)
        d_token이 n_heads로 나누어떨어지지 않으면 ValueError.
        dropout은 attention 가중치에 적용한다.
        """
        super().__init__()
        raise NotImplementedError("직접 구현")

    def forward(self, x: Tensor) -> Tensor:
        """
        x    : (B, T, d_token)
        출력 : (B, T, d_token)
        head마다 softmax(q k^T / sqrt(d_head)) v, head를 이어 붙인 뒤 out을 통과시킨다.
        """
        raise NotImplementedError("직접 구현")


class ReGLU(nn.Module):
    """마지막 축을 반으로 나눠 앞쪽 * relu(뒤쪽)."""

    def forward(self, x: Tensor) -> Tensor:
        a, b = x.chunk(2, dim=-1)  # chunk : 텐서를 지정한 축에서 같은 크기 조각으로 나눠
        return a * F.relu(b)


class Block(nn.Module):
    """PreNorm 블록. 첫 블록은 attention 앞의 LayerNorm을 뺀다 (논문)."""

    def __init__(self, d_token, n_heads, d_hidden, attention_dropout, ffn_dropout, first):
        super().__init__()
        # nn.LayerNorm : 토큰마다 평균 0, 분산 1로 맞추고 학습되는 배율/이동을 곱해
        self.norm1 = nn.Identity() if first else nn.LayerNorm(d_token)
        self.attention = MultiheadAttention(d_token, n_heads, attention_dropout)
        self.norm2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(nn.Linear(d_token, 2 * d_hidden), ReGLU(), nn.Dropout(ffn_dropout),
                                 nn.Linear(d_hidden, d_token))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.norm1(x))  # residual 연결: 입력에 변화량을 더해
        return x + self.ffn(self.norm2(x))


class FTTransformer(nn.Module):
    """토큰화 -> CLS 토큰 추가 -> 블록 -> CLS 토큰으로 예측. 출력은 logit (B,)."""

    def __init__(self, n_features, d_token=192, n_blocks=3, n_heads=8, ffn_factor=4 / 3,
                 attention_dropout=0.2, ffn_dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        # nn.Parameter : 학습되는 텐서로 등록해. 그냥 텐서를 담으면 optimizer가 못 찾는다
        self.cls = nn.Parameter(torch.randn(1, 1, d_token) * d_token ** -0.5)
        # nn.ModuleList : 하위 모듈을 담는 list. 파이썬 list와 달리 파라미터가 등록돼
        self.blocks = nn.ModuleList(
            Block(d_token, n_heads, int(d_token * ffn_factor), attention_dropout, ffn_dropout, i == 0)
            for i in range(n_blocks))
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.tokenizer(x)
        # expand : 복사 없이 배치 크기만큼 늘려 보여줘. cat : 텐서를 지정한 축으로 이어 붙여
        x = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0]).squeeze(-1)

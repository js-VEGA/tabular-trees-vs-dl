"""FT-Transformer (Gorishniy et al., 2021), 수치 feature 전용. 통과 기준: python -m unittest tests.test_ft_transformer

FeatureTokenizer와 MultiheadAttention은 torch 내장 모듈 없이 구현했다. 작성 분담과 원본과의 차이는 결정 0002에 있다.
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
        self.weight = nn.Parameter(torch.empty(n_features, d_token))  # 자리만 잡아. 값은 아래에서 채워
        self.bias = nn.Parameter(torch.empty(n_features, d_token))
        bound = d_token ** -0.5                                       # 1/√d_token
        nn.init.uniform_(self.weight, -bound, bound)                  # 균등분포 난수로 제자리에서 채워
        nn.init.uniform_(self.bias, -bound, bound)
    def forward(self, x: Tensor) -> Tensor:
        """
        x    : (B, n_features)
        출력 : (B, n_features, d_token). j번째 토큰 = x[:, j] * weight[j] + bias[j]
        """
        x = x.unsqueeze(-1)                  # (B, n_features) -> (B, n_features, 1)
        return x * self.weight + self.bias   # (B, n_features, d_token)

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
        if d_token % n_heads != 0:                  # head끼리 폭을 똑같이 못 나누면 만들지 마
            raise ValueError(f"d_token {d_token}이 n_heads {n_heads}로 나누어떨어지지 않는다")
        self.n_heads = n_heads                      # head 개수
        self.d_head = d_token // n_heads            # head 하나의 폭 = d_token / n_heads
        self.q = nn.Linear(d_token, d_token)        # 질문 만드는 층. (..., d_token) -> (..., d_token)
        self.k = nn.Linear(d_token, d_token)        # 색인 만드는 층. shape 같아
        self.v = nn.Linear(d_token, d_token)        # 내용 만드는 층. shape 같아
        self.out = nn.Linear(d_token, d_token)      # 합친 head들을 섞는 층. shape 같아
        self.dropout = nn.Dropout(dropout)          # attention 가중치를 확률적으로 0으로 (학습 때만)
        # zeros_ : 텐서를 0으로 제자리에서 채워. 원본 코드처럼 편향만 0, 가중치는 기본값 그대로
        nn.init.zeros_(self.q.bias)
        nn.init.zeros_(self.k.bias)
        nn.init.zeros_(self.v.bias)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        x    : (B, T, d_token)
        출력 : (B, T, d_token)
        head마다 softmax(q k^T / sqrt(d_head)) v, head를 이어 붙인 뒤 out을 통과시킨다.
        """
        B, T, D = x.shape                           # 배치, 토큰 수, 폭(d_token)
        split = (B, T, self.n_heads, self.d_head)   # D를 (n_heads, d_head)로 쪼갠 모양
        # view : 복사 없이 모양만 바꿔. transpose(1, 2) : T축과 head축을 맞바꿔
        q = self.q(x).view(split).transpose(1, 2)   # (B,T,D) -> (B,T,H,d) -> (B,H,T,d)
        k = self.k(x).view(split).transpose(1, 2)   # (B,T,D) -> (B,H,T,d)
        v = self.v(x).view(split).transpose(1, 2)   # (B,T,D) -> (B,H,T,d)
        # @ : 마지막 두 축끼리 행렬곱. 앞 축(B,H)은 각각 따로 계산돼
        score = q @ k.transpose(-2, -1) / self.d_head ** 0.5  # (B,H,T,d) @ (B,H,d,T) -> (B,H,T,T)
        weight = score.softmax(dim=-1)              # (B,H,T,T). 토큰마다 "누구를 볼지" 비율, 행 합 1
        weight = self.dropout(weight)               # (B,H,T,T)
        mixed = weight @ v                          # (B,H,T,T) @ (B,H,T,d) -> (B,H,T,d)
        # reshape : transpose 뒤에는 메모리가 안 이어져서 view 대신 써
        mixed = mixed.transpose(1, 2).reshape(B, T, D)  # (B,H,T,d) -> (B,T,H,d) -> (B,T,D)
        return self.out(mixed)                      # (B,T,D)


class ReGLU(nn.Module):
    """마지막 축을 반으로 나눠 앞쪽 * relu(뒤쪽)."""

    def forward(self, x: Tensor) -> Tensor:
        a, b = x.chunk(2, dim=-1)  # chunk : 텐서를 지정한 축에서 같은 크기 조각으로 나눠
        return a * F.relu(b)


class Block(nn.Module):
    """PreNorm 블록. 첫 블록은 attention 앞의 LayerNorm을 뺀다 (논문)."""

    def __init__(self, d_token, n_heads, d_hidden, attention_dropout, ffn_dropout, residual_dropout, first):
        super().__init__()
        # nn.LayerNorm : 토큰마다 평균 0, 분산 1로 맞추고 학습되는 배율/이동을 곱해
        self.norm1 = nn.Identity() if first else nn.LayerNorm(d_token)
        self.attention = MultiheadAttention(d_token, n_heads, attention_dropout)
        self.norm2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(nn.Linear(d_token, 2 * d_hidden), ReGLU(), nn.Dropout(ffn_dropout),
                                 nn.Linear(d_hidden, d_token))
        self.residual_dropout = nn.Dropout(residual_dropout)  # 입력에 더하기 전의 변화량에만 적용해

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.residual_dropout(self.attention(self.norm1(x)))  # residual 연결: 입력에 변화량을 더해
        return x + self.residual_dropout(self.ffn(self.norm2(x)))


class FTTransformer(nn.Module):
    """토큰화 -> CLS 토큰 추가 -> 블록 -> CLS 토큰으로 예측. 출력은 logit (B,)."""

    def __init__(self, n_features, d_token=192, n_blocks=3, n_heads=8, ffn_factor=4 / 3,
                 attention_dropout=0.2, ffn_dropout=0.1, residual_dropout=0.0):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        # nn.Parameter : 학습되는 텐서로 등록해. 그냥 텐서를 담으면 optimizer가 못 찾는다
        self.cls = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.uniform_(self.cls, -d_token ** -0.5, d_token ** -0.5)  # tokenizer와 같은 범위
        # nn.ModuleList : 하위 모듈을 담는 list. 파이썬 list와 달리 파라미터가 등록돼
        self.blocks = nn.ModuleList(
            Block(d_token, n_heads, int(d_token * ffn_factor), attention_dropout, ffn_dropout,
                  residual_dropout, i == 0)
            for i in range(n_blocks))
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.tokenizer(x)
        # expand : 복사 없이 배치 크기만큼 늘려 보여줘. cat : 텐서를 지정한 축으로 이어 붙여
        x = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0]).squeeze(-1)

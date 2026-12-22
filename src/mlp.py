"""MLP 모델. 직접 구현하는 파일. 통과 기준: python -m unittest tests.test_mlp

nn.Module 은 C++의 추상 베이스 클래스처럼 상속해서 쓴다. model(x)를 부르면 operator()가
forward를 부르는 것처럼 동작하고, self.xxx 로 담은 하위 레이어의 파라미터는 자동 등록된다.
"""
from torch import Tensor, nn


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden_dim: int, n_layers: int, dropout: float):
        """
        n_in       : 입력 feature 수 (전처리와 one-hot을 거친 뒤의 열 수)
        hidden_dim : 은닉층 너비
        n_layers   : 은닉층 개수 (1 이상, 출력층은 세지 않는다)
        dropout    : 은닉층에 적용하는 dropout 확률 (0이면 끔)
        """
        super().__init__()  # C++의 베이스 클래스 생성자 호출. 레이어를 담기 전에 먼저 불러야 해
        layers = []
        in_dim = n_in  # 첫 층만 입력 크기가 n_in이고, 그 뒤로는 hidden_dim
        for _ in range(n_layers):
            # nn.Linear(a, b) : (행, a) -> (행, b) 로 바꾸는 가중치 행렬 + 편향. 학습되는 파라미터가 여기 있어
            # nn.Dropout(p)   : 학습 모드에서만 값을 확률 p로 0으로 만든다 (eval()에서는 자동으로 꺼짐)
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))  # 출력층: 행마다 숫자 하나. 활성화 함수는 없다
        # nn.Sequential(*리스트) : 리스트를 풀어서 순서대로 통과시키는 묶음. 파이썬 list에 그냥 두면
        # 파라미터가 등록되지 않아 optimizer가 못 찾는다 (C++의 vector<Layer> vs 등록되는 멤버의 차이)
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """
        입력 x : (B, n_in) float32. B는 배치 크기이고 1일 수도 있다.
        출력   : (B,) float32. 행마다 숫자 하나. (B, 1)이 아니다.
                 값은 표준화된 타깃 스케일이고, 원래 스케일로 되돌리는 건 학습 루프가 한다.
        """
        # self.net(x) : Sequential이 담은 레이어를 순서대로 통과시킨다. 결과 shape은 (B, 1)
        # squeeze(-1) : 마지막 축만 제거해서 (B,)로 만든다. 그냥 squeeze()는 B=1일 때 배치 축까지 지워서 0차원이 된다
        return self.net(x).squeeze(-1)

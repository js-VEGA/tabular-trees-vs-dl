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
        raise NotImplementedError("직접 구현")

    def forward(self, x: Tensor) -> Tensor:
        """
        입력 x : (B, n_in) float32. B는 배치 크기이고 1일 수도 있다.
        출력   : (B,) float32. 행마다 숫자 하나. (B, 1)이 아니다.
                 값은 표준화된 타깃 스케일이고, 원래 스케일로 되돌리는 건 학습 루프가 한다.
        """
        raise NotImplementedError("직접 구현")

# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 301 | 7팀 | 강혜성, 김민기, 김민성 | AI를 학습하는데까지 사용<br>구현은 직접 하고 모여서 전체 리뷰 진행 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, 128)
-> ReLU                       (B, 128)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 / db2 / dx
-> ReLU backward              (B, 128)
-> Affine 1 backward          dW1 / db1 / dx
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.
- 순전파 이후 손실을 구한 다음, 이 gradient부터 시작해서 역전파를 해야 파라미터가 옳게 갱신될 수 있기 때문이다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape
  - 각각 (n, 784), (784, 128), (128,)
- `dW = x.T @ dout`이 되는 이유
  - `dout`은 (n, 128) 형태의 행렬이고, x는 (n, 784) 형태의 행렬이다. 이때 dW의 크기를 W의 크기와 맞춰야 하므로 x를 전치하여(T) dout과 곱해야 한다.
- `db`를 batch 방향으로 합산하는 이유
  - b는 덧셈이라 국소 기울기가 1이고, 같은 b가 batch의 모든 행에 쓰였으니 연쇄법칙에 따라 각 행의 dout을 세로로 더한 것이 db다.
- forward 입력을 저장해야 하는 이유
  - 나중에 backward에서 이 값을 재사용하기 때문이다.

### 2.2 ReLU

- forward에서 저장한 mask
  - 입력으로 들어오는 행렬에서 요소가 0보다 작거나 같은 곳이 true, 나머지가 false인 bool 행렬
- backward에서 gradient가 0이 되는 위치와 이유
  - ReLU 함수를 미분하면 0보다 큰 곳은 1, 0 이하는 0이기 때문에, forward에서 쓴 mask를 재사용하면 된다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이
  - logits는 단순 출력값이고, 이걸 softmax까지 적용시켜야 확률이 나오게 된다.
- max-shift를 적용한 이유
  - 컴퓨터가 오버플로를 일으키는 것을 방지하기 위해서 적용한다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유
  - 이때 softmax를 적용하면 모든 확률이 0.1이고, `-ln(0.1) == ln(10)`으로 일정한 loss가 나오게 된다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미
  - 정답인 걸 정답으로 밀어주고, 오답인 걸 오답으로 밀어주는 역할을 한다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유
  - gradient는 절댓값이 커졌을 때 정답에서 멀어진다는 것이므로, 절댓값이 작아지는 쪽으로 이동해야 한다.
- 파라미터를 제자리에서 갱신해야 하는 이유
  - `-=` 연산자 대신 `-` 연산자를 쓰게되면 모델이 옛 행렬만 보게 되어 파라미터가 갱신되지 않는다.
- 한 미니배치에서 실행한 네 단계
  - `Forward -> Loss -> Backward -> Update`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | [[10. 12. 14.]<br>[20. 26. 32.]]<br>(2, 3) | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.0 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 |  ->  | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 통과 | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% |
| 실행 시간 | 9.8s |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| 터미널에서 `selfcheck.py --all` 실행 시 `No module named pytest`, `No module named 'numpy'` 발생 | `requirements.txt` 패키지가 설치되지 않았다 | `python tools/selfcheck.py --all` | 터미널의 기본 `python`이 conda `mnist-nn` 환경이 아니라 시스템 Python 3.15였다. 패키지는 `mnist-nn` 환경에만 설치되어 있었다. | `conda activate mnist-nn` 후 다시 실행해 36 passed, MNIST baseline 정상 실행 확인 |
| 같은 baseline이 터미널에서는 약 13초, Jupyter Notebook에서는 약 72초 걸림. epoch당 시간도 4~10초로 들쭉날쭉함 | 실행 환경(Python/NumPy 버전) 차이 또는 Jupyter가 다른 방식으로 실행한다 | Jupyter 커널과 같은 anaconda base Python으로 터미널에서 같은 코드 실행 → epoch당 약 0.7초. 작업 관리자에서 CPU 사용률이 터미널 약 20%, Jupyter 약 5% | 환경 차이가 아니었다. Windows 전원 모드가 '균형 조정'이라 창 없이 백그라운드로 도는 Jupyter 커널의 CPU 사용이 제한됐다. | 전원 모드를 변경해 속도 정상화 확인. 실행 속도와 상관없이 loss(0.4561 → 0.0903)와 정확도(97.05%)는 동일했다. |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| Claude Code (Claude Opus 5.5) | Dropout이 정확히 무엇이고, 켰을 때 학습 loss가 더 높아지는 이유 | `TwoLayerNet(use_dropout=True)`로 학습해서 loss가 높아지는 것을 관찰했고, 이름만 보고 출력을 일부러 손실시키는 기능이라고 추측했다 | `layers.py`의 `Dropout.forward`를 읽고 mask가 0 또는 1/0.8(=1.25)이며 `train=False`에서는 그대로 통과함을 확인했다. 학습 loss가 아니라 `evaluate()`의 테스트 정확도로 비교해야 한다는 점을 확인했다. |
| Claude Code (Claude Opus 5.5) | Adam이 SGD보다 epoch당 시간이 오래 걸리는 이유, 다른 최적화 방법(Momentum, AdaGrad, RMSProp, AdamW) | Adam으로 학습해서 epoch당 약 15초로 늘어나는 것을 관찰했다 | `optimizers.py`의 Adam 코드에서 스텝마다 m, v 갱신 등 원소별 연산이 SGD보다 훨씬 많음을 확인했다. 터미널에서 같은 조건으로 3 epoch씩 비교해 SGD 약 0.73초, Adam 약 1.5초로 약 2배 차이를 확인했다. |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념:
  - Affine, ReLU, SoftmaxWithLoss의 forward/backward와 각 gradient의 shape
  - Dropout: 학습 때 무작위로 뉴런 출력을 0으로 만들고 남은 값을 1/keep_ratio로 키워 기댓값을 유지한다. 추론 때는 그대로 통과시킨다.
  - Adam = Momentum(m) + RMSProp(v) + 편향 보정. 원소별 연산이 많아 SGD보다 스텝당 계산이 무겁다.
- 아직 설명하기 어려운 개념:
  - AdamW가 가중치 감쇠를 gradient와 분리해야 하는 이유를 수식으로 끝까지 따라가는 것
  - Adam의 편향 보정(bias1, bias2)이 학습 초반에 왜 필요한지
- 다시 구현한다면 먼저 확인할 것:
  - 터미널과 Jupyter 커널이 어떤 Python 환경을 쓰는지 먼저 확인한다.
  - 실행 시간을 비교할 때는 전원 모드처럼 코드 밖의 조건도 같게 맞춘다.
  - Dropout이나 optimizer를 비교할 때는 학습 loss가 아니라 같은 seed에서 테스트 정확도로 비교한다.

# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
|  |  | sikhesung | 함수 하나씩 직접 구현하고 해당 테스트로 확인한 뒤, 문제별로 커밋을 나눠 `feat/sikhesung` 브랜치에 올림 |

## 1. 전체 학습 흐름

실제 실행한 batch의 shape를 채우세요. (MNIST baseline: B = 128, H = 128)

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

앞 단계의 결과가 다음 단계의 재료이기 때문이다. Forward로 점수(logits)가 있어야 손실을 계산할 수 있고, 손실이 있어야 그 손실에 대한 기울기를 거꾸로 구할 수 있으며, 기울기(`model.grads`)가 채워져야 파라미터를 옮길 수 있다. 순서를 바꾸면 비어 있거나 이전 미니배치의 값을 쓰게 된다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: x (N, 784) @ W (784, 128) → (N, 128), 여기에 b (128,)가 브로드캐스트로 N개 행 모두에 더해진다.
- `dW = x.T @ dout`이 되는 이유: dW는 W와 같은 (784, 128)이어야 한다. 재료인 x (N, 784)와 dout (N, 128)을 곱해 (784, 128)을 만들려면 x를 전치해야 하고, 이 조합만 shape가 맞는다. 각 가중치 W[i, j]는 입력 i와 출력 j를 잇기 때문에, 그 기울기는 샘플마다 (입력 i 값 × 출력 j 기울기)를 모두 더한 것이 된다.
- `db`를 batch 방향으로 합산하는 이유: forward에서 같은 b가 N개 샘플에 모두 복사되어 더해졌으므로, backward에서는 N개 샘플의 기울기를 axis=0으로 합쳐야 b의 기울기 (128,)가 된다.
- forward 입력을 저장해야 하는 이유: backward는 dout만 받는데, dW를 계산하려면 forward 때 들어온 x가 다시 필요하다. 그래서 `self.x`에 저장해 둔다.
- dx = dout @ W.T: forward는 W로 784 → 128로 갔으므로, backward는 같은 가중치를 뒤집어 128 → 784로 돌려보낸다.

### 2.2 ReLU

- forward에서 저장한 mask: `x <= 0`인 위치를 True로 표시한 불리언 배열 (`self.mask`). 출력은 x의 복사본에서 mask 위치만 0으로 바꾼 것이다.
- backward에서 gradient가 0이 되는 위치와 이유: forward 때 x <= 0이었던 위치. 그 칸은 출력이 0으로 막혀 있어서 입력을 조금 바꿔도 출력이 변하지 않으므로 기울기가 0이다. 통과시킨 칸은 출력 = 입력이라 dout을 그대로 전달한다.

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 마지막 Affine의 날것 점수라 음수도 되고 합도 정해져 있지 않다. 확률은 softmax를 거쳐 0~1 사이이고 행 합이 1이다. 크기 순서는 같다.
- max-shift를 적용한 이유: exp는 입력이 조금만 커져도 overflow가 나서 inf, inf/inf = nan이 된다. 행마다 최댓값을 빼면 가장 큰 값이 exp(0) = 1이 되어 안전하고, 분자와 분모에 같은 e^(−max)가 곱해져 약분되므로 결과는 같다. `axis=1, keepdims=True`로 (N, 1)을 만들어야 행마다 빠진다.
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 점수 10개가 같으면 확률이 모두 1/10이 되고, 손실 = −log(1/10) = ln(10) = 2.3026이다.
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 정답 칸은 (확률 − 1) < 0이라 점수를 올리라는 신호, 나머지 칸은 확률만큼 점수를 내리라는 신호다. 예측이 정답과 다를수록 기울기가 크다. forward에서 batch 평균을 냈으므로 backward에서도 batch_size로 나눈다. 각 행의 합은 0이다.

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: 기울기는 파라미터를 키울 때 손실이 커지는 정도다. 마이너스를 붙여 움직이면 기울기가 양수든 음수든 손실이 줄어드는 쪽으로 간다(W ← W − lr × dW).
- 파라미터를 제자리에서 갱신해야 하는 이유: `TwoLayerNet`은 params dict의 배열을 Affine 층에 그대로 넘겨 공유한다. `params[key] = params[key] - ...`로 쓰면 새 배열이 params에만 붙고 층은 옛 배열을 계속 써서 학습이 안 된다(에러 없음). `-=`는 그 배열 자체를 바꿔서 층에도 반영된다. 실제 Affine으로 두 방식을 실행해 층의 W가 바뀌는지 비교했다.
- 한 미니배치에서 실행한 네 단계: `logits = model.forward(x_batch, train=True)` → `loss = criterion.forward(logits, y_batch)` → `dout = criterion.backward()`, `model.backward(dout)` → `optimizer.update(model.params, model.grads)`. 손실은 `batch_losses`에 모아 에폭마다 평균을 기록한다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | affine 8, relu 5, softmax_with_loss 11, sgd 4 모두 통과 | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln(10) = 2.3026), `TwoLayerNet(seed=0)`, MNIST 128개 | 출력층 forward |
| gradient check | 최대 상대 오차 | 통과, 0.00e+00 (hidden 16, 샘플 8개, 파라미터별 6곳, 모든 위치의 절대 차이가 atol 1e-8 이하) | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007 (Adam lr=0.001, 5에폭), 모든 파라미터 변화 True | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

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
| 관찰한 정확도 | 97.05% (테스트 10,000장) |
| 실행 시간 | 약 44초 (CPU) |

에폭별 loss: 0.4561, 0.2478, 0.1990, 0.1681, 0.1464, 0.1300, 0.1169, 0.1067, 0.0979, 0.0903으로 매 에폭 줄었다.

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

테스트 이미지 앞 10장(정답 7 2 1 0 4 1 4 9 5 9)에 대해 학습 전에는 `3 2 2 3 2 2 2 2 1 0`으로 대부분 2라고 답해 1장만 맞았다. 학습 후에는 `7 2 1 0 4 1 4 9 6 9`로 10장 중 9장을 맞혔고, 5를 6으로 본 1장만 틀렸다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| ReLU.forward에서 `TypeError: 'method' object does not support item assignment` | 0을 넣는 문법이 틀렸다 | `pytest tests/test_relu.py::TestReLUForward` | `self.forward[...] = 0`처럼 함수에 대입함. 대괄호 앞에는 복사본 배열, 안에는 mask가 와야 함 | ReLU forward 3개 통과 |
| SoftmaxWithLoss.backward에서 `TypeError: arange() requires stop to be specified.` | 정답 칸 인덱싱이 틀렸다 | logits (2, 3), 정답 [2, 0] | `np.arange()` 괄호와 열 번호를 비워 둠. `dx.shape[self.y_true]`처럼 자리 번호 자리에 값을 넣기도 함 | `dx.shape[0]`, `dx[np.arange(N), self.y_true] -= 1`, `dx /= N`으로 softmax 11개 통과 |
| train() 테스트 4개 실패, `Mean of empty slice`, `assert nan < (nan * 0.9)` | TODO 네 줄 중 하나가 틀렸다 | `pytest tests/test_training_smoke.py` | TODO를 채우며 원래 있던 `batch_losses.append(loss)`를 지워 빈 리스트의 평균이 nan이 됨. 파라미터 변화 테스트는 통과해서 학습은 되고 기록만 안 된 것을 알 수 있었음 | 반복문 안에 다시 넣어 36개 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재 3.5.2절 | softmax 오버플로 방지를 위한 최댓값 빼기 | `np.max(logits, axis=1, keepdims=True)`를 직접 작성 | `test_numerically_stable_for_large_logits` 통과 |
| 교재 4.4절 | 경사하강법 W ← W − η·∂L/∂W | SGD 수식 확인 | `test_sgd.py` 4개 통과 |
| AI (Claude) | axis·keepdims 설명, Softmax 문법 연습장 페이지 | softmax forward 1~4단계를 한 줄씩 직접 작성 | 작은 배열로 (N,)와 (N,1) 비교, Day 1 13개 통과 |
| AI (Claude) | softmax forward의 clip → log → mean 네 줄 코드 | 정답 칸 고르기까지 직접 작성 | 예시 입력 손실 0.7531 일치 |
| AI (Claude) | Affine.backward의 shape 맞추기 방법과 `dW = x.T @ dout`, W를 뒤집는 이유 | db = sum(dout, axis=0)을 직접 작성 | dW·db·dx shape 확인, gradient check 통과 |
| AI (Claude) | SGD.update 두 줄, train() TODO 3·4 코드, SGD 움직여 보기 페이지 | TODO 1·2(forward, loss)를 직접 작성 | 실제 Affine으로 `-=`와 `=` 비교, 36개 통과 |
| AI (Claude) | 학습 로그와 이 REPORT 정리 | 학습 로그 초안을 직접 작성 | 실행한 테스트·baseline 출력과 대조 |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: Affine forward의 shape 흐름, softmax에서 최댓값을 빼고 `axis=1, keepdims=True`로 행마다 계산하는 이유, 정답 칸을 `[np.arange(N), y]`로 고르는 방법, `-=`로 제자리 갱신해야 하는 이유, forward에서 x·mask·y_prob를 저장하는 이유
- 아직 설명하기 어려운 개념: `dW = x.T @ dout`과 softmax backward 식이 연쇄법칙으로 어떻게 나오는지(책 5장을 아직 읽지 않음), 일반화와 과적합
- 다시 구현한다면 먼저 확인할 것: 함수의 인자·반환 shape(docstring), 값과 자리 번호(`shape[0]`)를 헷갈리지 않았는지, 원래 있던 코드 줄을 지우지 않았는지, 원본 배열을 바꾸면 안 되는 곳에서 `.copy()`를 썼는지

# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-11-27

### 오늘 직접 구현한 것

- ReLU.forward
- Affine.forward
- SoftmaxWithLoss.forward

### 오늘 확인한 shape와 수식

- 입력/출력 shape: Affine: x (N, 784) @ W (784, 128) + b (128,) → (N, 128)
- 손으로 확인한 계산: softmax [1, 2, 3] → 최댓값 빼기 [-2, -1, 0] → 확률 [0.09, 0.24, 0.67]
- 반드시 성립해야 하는 조건: softmax 확률의 각 행 합은 1이다

### 막힌 지점과 해결 과정

- 증상: 행과 열을 더하는데 if를 써서 더하는데 안 더해진이유
- 내가 세운 가설: 문법이 잘못된것일것이다 문법을 고쳐보자
- 시도 1: 행과 열을 np.으로 가져와서 사용하기
- 시도 2: 리스트를 따로만들어서 더하기
- 해결 또는 다음 확인 항목: @연산자가 존재한다는걸 알았습니다

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3.5.2절 | 오버플로 방지를 위한 최댓값 빼기 | test_numerically_stable_for_large_logits 통과 |
| AI (Claude) | axis와 keepdims 설명, 연습장 페이지 | 작은 배열로 (N,)와 (N,1) 비교 |
| AI (Claude) | clip → log → mean 네 줄 코드 | 예시 입력의 손실 0.7531이 표의 값과 일치, pytest 13개 통과 |
| AI (Claude) | 학습 로그의 질문 답 교정(@ 연산자, x.max, Affine의 x 저장, ln(10)) | 작은 배열로 x.max(axis=1)와 np.max(x, axis=1) 결과 비교 |

### 코드 없이 답할 질문 3개

1. Affine.forward가 입력 x를 저장해야 하는 이유는? (backward에서 dW를 계산할 때 forward 때 들어온 x가 다시 필요하기 때문)
2. logits와 확률은 어떻게 다른가? (logits는 날것 그대로의 점수라 음수도 되고 합도 정해져 있지 않고, 확률은 softmax를 통과시켜 0~1 사이로 만들고 행 합이 1이 되게 정제한 값이다. 크기 순서는 같다)
3. 모든 logits가 같을 때 loss가 ln(10)인 이유는? (점수 10개가 다 같으면 확률이 모두 1/10이 되고, 손실 = -log(1/10) = ln(10) = 2.3026이기 때문)

### 내가 추가로 궁금했던 것

- @연산자는 뭘하는 연산자인지 (행렬 곱. 앞 행렬의 행과 뒤 행렬의 열을 칸끼리 곱한 뒤 더한다. np.dot과 같고, *는 같은 칸끼리 곱하기라서 다르다)
- np.max(x) 대신 x.max()를 써도 되는지 (된다. x.max()는 배열 x가 가진 메서드라서 np.max(x, axis=1)과 x.max(axis=1)의 결과가 같다)

## Day 2 - 2026-11-30

### 오늘 직접 구현한 것

- SoftmaxWithLoss.backward
- ReLU.backward
- Affine.backward

### 오늘 확인한 shape와 수식

- 입력/출력 shape: Affine.backward에서 dW = x.T @ dout → (784, N) @ (N, 128) = (784, 128), db = sum(dout, axis=0) → (128,), dx = dout @ W.T → (N, 128) @ (128, 784) = (N, 784). 각각 W, b, x와 같은 shape
- 손으로 확인한 계산: softmax backward에서 확률 [0.09, 0.24, 0.67], 정답 2 → 정답 칸에서 1 빼기 [0.09, 0.24, -0.33] → batch_size로 나누기
- 반드시 성립해야 하는 조건: softmax backward의 dx 각 행 합은 0이다 / ReLU backward는 forward 때 x <= 0이었던 칸의 기울기가 0이다

### 막힌 지점과 해결 과정

- 증상: SoftmaxWithLoss.backward 테스트 5개가 `TypeError: arange() requires stop to be specified.`로 실패
- 내가 세운 가설: 정답 칸을 고르는 인덱싱이 잘못됐다
- 시도 1: `dx[np.arange(), ] -= 1`처럼 괄호와 열 번호를 비워 둠 → 에러
- 시도 2: `batch_size = dx.shape[self.y_true]`로 씀 → 자리 번호 자리에 값을 넣는 실수(Day 1의 shape[128]과 같은 실수)
- 해결 또는 다음 확인 항목: `batch_size = dx.shape[0]`, `dx[np.arange(batch_size), self.y_true] -= 1`로 고침. 나누기는 정답 칸만이 아니라 `dx /= batch_size`로 전체를 나눠야 했음

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | .copy()와 =의 차이, 정답 칸 인덱싱 설명 | test_backward_does_not_modify_stored_probabilities 통과 |
| AI (Claude) | Affine.backward의 shape 맞추기 방법, dW = x.T @ dout 코드, W를 뒤집는 이유 | dW·db·dx shape가 W·b·x와 같은지 확인, selfcheck --day 2 26개 통과(gradient check 포함) |

### 코드 없이 답할 질문 3개

1. dW, db, dx의 shape는 각각 무엇과 같아야 하는가? (dW는 W, db는 b, dx는 x와 같아야 한다. 파라미터 하나하나마다 기울기가 하나씩 있어야 하기 때문)
2. ReLU backward에서 gradient가 0이 되는 위치는 어디인가? (forward 때 x <= 0이라 0으로 막혔던 위치. 그 칸은 입력을 조금 바꿔도 출력이 0 그대로라 기울기가 0이다)
3. gradient check는 어떤 두 gradient를 비교하는가? (파라미터를 아주 조금 올렸다 내렸다 해서 손실 변화를 직접 잰 수치 미분과, backward가 계산한 기울기를 비교한다)

### 내가 추가로 궁금했던 것

- dx를 구할 때 W를 왜 뒤집는지 (forward는 W로 784 → 128로 갔으니, backward는 반대로 128 → 784로 돌려보내야 해서 W.T를 쓴다)

## Day 3 - 2026-11-30

### 오늘 직접 구현한 것

- SGD.update
- train()의 Forward → Loss → Backward → Update 연결

### 오늘 확인한 shape와 수식

- 입력/출력 shape: train()에서 x_batch (N, 784) → logits (N, 10) → loss (스칼라) → dout (N, 10) → model.grads (params와 같은 key, 같은 shape)
- 손으로 확인한 계산: w = 2.0, 기울기 = 0.5, lr = 0.1 → w ← 2.0 − 0.1 × 0.5 = 1.95
- 반드시 성립해야 하는 조건: update는 `-=`로 제자리 갱신해야 Affine 층의 W도 같이 바뀐다

### 막힌 지점과 해결 과정

- 증상: train() 테스트 4개 실패, `RuntimeWarning: Mean of empty slice`, `assert nan < (nan * 0.9)`
- 내가 세운 가설: TODO 네 줄 중 하나가 틀렸다
- 시도 1: model.backward()에 인자를 안 넣음 → dout을 넘겨야 함. logits를 기울기로 착각했는데 logits는 forward 점수, dout이 backward 기울기였음
- 시도 2: TODO를 채우면서 원래 있던 `batch_losses.append(loss)` 줄을 지워서, 빈 리스트의 평균이 nan이 됨
- 해결 또는 다음 확인 항목: 그 줄을 반복문 안(12칸 들여쓰기)에 다시 넣어서 selfcheck --all 36개 통과. 다음은 MNIST baseline 1회 실행과 REPORT.md

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.4절 | 경사하강법 W ← W − η·∂L/∂W | test_sgd.py 4개 통과 |
| AI (Claude) | SGD.update 두 줄 코드, 딕셔너리 반복과 -= 설명, SGD 움직여 보기 페이지 | 실제 Affine으로 -=와 = 방식을 실행해 층의 W가 바뀌는지 비교 |
| AI (Claude) | train() TODO 3·4 코드, batch_losses.append 줄이 빠진 원인 | test_training_smoke.py 6개 통과, selfcheck --all 36개 통과 |
| AI (Claude) | 학습 로그 Day 2·3 정리 | 실행한 테스트 결과와 대조 |

### 코드 없이 답할 질문 3개

1. SGD가 파라미터 배열을 제자리에서 갱신해야 하는 이유는 무엇인가? (params와 Affine 층이 같은 배열을 공유하기 때문. `=`로 새 배열을 만들면 params만 바뀌고 층은 옛 가중치를 계속 써서 학습이 안 된다)
2. Forward, Loss, Backward, Update가 이 순서인 이유는 무엇인가? (점수가 있어야 손실을 계산하고, 손실이 있어야 기울기를 구하고, 기울기가 있어야 파라미터를 옮길 수 있다. 앞 단계의 결과가 다음 단계의 재료다)
3. loss 감소가 일반화 성능까지 보장하지 않는 이유는 무엇인가? (학습 손실은 학습 데이터에 대한 값이라, 학습 데이터에만 지나치게 맞추면 처음 보는 테스트 데이터에서는 틀릴 수 있다. 그래서 테스트 데이터로 따로 확인해야 한다)

### 내가 추가로 궁금했던 것

- batch_losses.append(loss)는 무슨 역할인지 (미니배치마다 손실을 모아 두는 바구니. 에폭이 끝나면 평균을 내서 loss_history에 기록한다. 학습 자체가 아니라 기록용이다)

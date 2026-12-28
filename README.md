# llama3-lora-family

LoRA from scratch, QLoRA and DoRA on Llama 3 8B: implementation, memory and accuracy comparison.

- **LoRA**: PEFT 없이 직접 구현 (`lora/lora_scratch.py`)하고, PEFT 결과와 일치하는지 테스트로 검증
- **QLoRA**: PEFT와 bitsandbytes 없이 직접 구현 (`qlora/qlora_scratch.py`)한 것과 Hugging Face PEFT + bitsandbytes 4bit (`qlora/`)
- **DoRA**: PEFT 없이 직접 구현 (`dora/dora_scratch.py`)한 것과 Hugging Face PEFT `use_dora=True` (`dora/`)

## 구조

```
common.py                    모든 방법이 공유: 인자, 모델 로딩, 학습 루프, 측정, 저장
data/                        데이터셋 코드 (학습 코드와 분리, --dataset으로 선택)
  commonsense.py             상식 추론 8종 (DoRA 논문): 프롬프트, 학습/테스트 파일, 정답 추출
  loader.py                  토큰화 (공통), 학습/평가 분할, 잘린 예시 제외, 배치 패딩
evaluation/                  평가 코드 (학습 코드와 분리)
  loss.py                    eval loss (검증 120개, 토큰 가중 평균)
  generate.py                greedy 배치 생성, 학습 전후 샘플
  accuracy.py                과제별 정답률: 옵션, 테스트셋 로딩, 정답 비교
  eval_accuracy.py           학습 없이 정답률만: 원래 모델, 또는 저장한 PEFT 어댑터 (--load_in_4bit: 4bit 기본 모델)
lora/
  lora_scratch.py            LoRA 직접 구현: LoRALinear, inject_lora, merge_lora, save/load
  train_lora_scratch.py      common.load_model() → inject_lora()       → common.run()
  train_lora_peft.py         common.load_model() → LoraConfig + PEFT   → common.run()
qlora/
  qlora_scratch.py           QLoRA 직접 구현: NF4 양자화, 이중 양자화, NF4Linear, quantize_model
  train_qlora_scratch.py     common.load_model() → quantize_model() → inject_lora() → common.run()
  train_qlora_peft.py        common.load_model(nf4_config()) → LoraConfig + PEFT → common.run()
dora/
  dora_scratch.py            DoRA 직접 구현: DoRALinear (LoRALinear + 크기 벡터 m), inject_dora, save/load
  train_dora_scratch.py      common.load_model() → inject_dora()       → common.run()
  train_dora_peft.py         common.load_model() → LoraConfig(use_dora=True) + PEFT → common.run()
tests/
  test_lora.py               작은 랜덤 Llama로 직접 구현 검증 (CPU, 다운로드 없음)
  test_dora.py               작은 랜덤 Llama로 PEFT DoRA가 논문 식과 같은지 검증 (CPU, 다운로드 없음)
  test_dora_scratch.py       DoRA 직접 구현이 논문 식, PEFT의 출력·gradient와 같은지 검증 (CPU, 다운로드 없음)
  test_qlora_scratch.py      QLoRA 직접 구현이 논문의 NF4 값, bitsandbytes의 4bit 가중치와 같은지 검증 (다운로드 없음)
  test_data.py               데이터 처리 검증 (CPU, 다운로드 없음)
  test_common.py             common.py 인자와 보조 함수 검증 (방법별 기본값, 출력 폴더)
  test_evaluation.py         평가 과제 이름, 평가 스크립트 인자 검증
outputs/                     학습 결과 (git에 올리지 않음)
```

방법별 스크립트는 "모델을 어떻게 불러오고 어댑터를 어떻게 붙이는가"만 다르고,
나머지는 모두 `common.py`, `data/`, `evaluation/`을 쓴다. 그래서 모든 방법이 같은 데이터, 같은 학습 루프,
같은 측정 방식으로 비교된다.

## LoRA 구현 요약

```
h = W0 x + (alpha / r) * B A x
W0: d x k (고정), A: r x k (Kaiming 초기화), B: d x r (0으로 초기화)
```

- 시작할 때 BA = 0이라 원본 모델과 출력이 같다
- 학습 파라미터는 층마다 r * (d + k)개
- 학습 후 W = W0 + (alpha / r) BA로 병합하면 추론 비용이 원본과 같다

## 준비 (서버)

1. Hugging Face에서 `meta-llama/Meta-Llama-3-8B` 접근 승인을 받고 로그인
2. 모델 다운로드 (`original/`은 Meta 원본 형식이라 제외, 약 16GB)
   ```bash
   hf download meta-llama/Meta-Llama-3-8B --exclude "original/*"
   ```
3. 패키지 설치 (PyTorch는 GPU의 CUDA 버전에 맞게 먼저 설치)
   ```bash
   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
   pip install --no-cache-dir -r requirements.txt
   ```
4. 구현 검증
   ```bash
   python -m pytest tests/ -q
   ```

## 데이터셋 (`--dataset`)

| 값 | 데이터 | 평가 |
|---|---|---|
| `commonsense` (기본, 본 실험) | DoRA 논문의 상식 추론 8종 (LLM-Adapters `commonsense_170k.json`, 약 17만 개) | eval loss + **8개 테스트셋 정답률** |

데이터 파일은 처음 실행할 때 `HF_HOME` 아래로 자동으로 받는다 (commonsense는 GitHub의 LLM-Adapters 저장소에서).
응답 토큰이 `max_len`에서 모두 잘린 예시는 제외한다.

## 실행 (L40S 48GB 한 장, 저장소 최상위 폴더에서)

`python -m 폴더.파일` 형식으로 실행한다. 그래야 `common.py`, `data/`, `lora/`를 함께 찾을 수 있다.

기본값이 DoRA 논문의 LLaMA3-8B LoRA 설정이라, 옵션 없이 실행하면 논문 설정 그대로 돈다.

```bash
# 1) 짧은 동작 확인: 학습 2,000개 × 1 epoch, 과제당 테스트 100개 (수십 분)
#    --output_dir을 꼭 따로 준다. 빼면 2)와 같은 폴더에 저장된다
CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/lora-peft-check

# 2) 논문 설정 (LLaMA3-8B LoRA: 평균 80.8). 17만 개 × 3 epoch라 약 17시간 걸린다
CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft

# 3) QLoRA: 같은 설정, 기본 가중치만 4bit(NF4). 짧은 확인 먼저, 그다음 본 실험
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_peft \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/qlora-peft-check
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_peft

# 4) DoRA: 논문의 LLaMA3-8B DoRA 설정 (평균 85.2). 짧은 확인 먼저, 그다음 본 실험
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/dora-peft-check
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft

# 5) DoRA 직접 구현: 4)와 같은 설정, PEFT 대신 dora/dora_scratch.py
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_scratch \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/dora-scratch-check
CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_scratch

# 6) QLoRA 직접 구현: 3)과 같은 설정, PEFT와 bitsandbytes 대신 qlora/qlora_scratch.py
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_scratch \
  --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
  --output_dir outputs/qlora-scratch-check
CUDA_VISIBLE_DEVICES=1 python -m qlora.train_qlora_scratch
```

### 훈련 조건 (본 실험, 기본값)

| 항목 | 값 |
|---|---|
| 모델 | Meta-Llama-3-8B (base), bf16, gradient checkpointing |
| 학습 데이터 | Commonsense 8종을 합친 `commonsense_170k.json`: 170,300개 (seed 42로 섞음) |
| 검증 데이터 | 같은 파일에서 뗀 120개 (eval loss용) |
| 테스트 데이터 | 8개 과제 테스트셋 전체 22,419개 (정답률용) |
| epoch / 배치 | 3 epoch / 배치 16 (grad_accum 1) → 31,932 스텝 |
| 최대 길이 | 256 토큰, 프롬프트까지 loss에 포함 |
| LoRA | q, k, v, up, down / r 32, alpha 64, dropout 0.05 → 학습 파라미터 56.6M (0.70%) |
| optimizer | AdamW, lr 3e-4, weight decay 0, grad clip 1.0 |
| lr 스케줄 | warmup 100 스텝 후 선형 감소 |
| 저장 | 1,000 스텝마다 어댑터 덮어쓰기, 끝난 뒤 최종 어댑터 사용 |
| 측정값 (L40S 1장) | 스텝당 약 1.87초, 최대 메모리 22.6GB, 학습 약 16.5시간 + 평가 10~15분 |

기본값은 DoRA 공식 코드(`NVlabs/DoRA`, `commonsense_reasoning/`)의 LLaMA3-8B 설정을 따른다.
옵션으로 바꿀 수 있다 (예: `--targets q_proj,v_proj --r 16`).

| 항목 | DoRA 코드 | 이 저장소 기본값 |
|---|---|---|
| 대상 층 | q, k, v, up, down | `--targets q_proj,k_proj,v_proj,up_proj,down_proj` |
| r, alpha, lr (LoRA) | 32, 64, 3e-4 | `--r 32 --alpha 64 --lr 3e-4` |
| 배치, epoch, warmup | 16, 3, 100 스텝 | `--batch_size 16 --grad_accum 1 --epochs 3 --warmup_steps 100` |
| 최대 길이, dropout | 256, 0.05 | `--max_len 256 --dropout 0.05` |
| loss 범위 | 프롬프트 포함 (`train_on_inputs=True`) | 같음 (`--no-train_on_inputs`면 응답만) |
| 검증 세트 | 학습 파일에서 120개 | `--num_eval 120` |
| 학습 데이터 | 검증 120개를 뺀 전부 | `--num_train -1` |
| 정밀도 | fp16 | bf16 |
| 체크포인트 | 80 스텝마다, 검증 loss가 가장 좋은 것 사용 | 마지막 어댑터 사용 (`--save_every 1000`은 중간 저장만) |
| 프롬프트 | 같은 문구, f-string 안의 들여쓰기 포함 | 같은 문구, 들여쓰기 없음 |
| 정답률 평가 | beam search 4개, 배치 1 | greedy, 배치 16 (훨씬 빠름) |

### QLoRA가 LoRA와 다른 점 (`qlora/train_qlora_peft.py`)

| 항목 | LoRA | QLoRA |
|---|---|---|
| 기본 가중치 | bf16 (약 16GB) | NF4 4bit + double quantization (선형층 약 5.5GB) |
| 계산 | bf16 | 4bit를 매 스텝 bf16으로 풀어서 계산 (그만큼 느림) |
| 어댑터, optimizer, 데이터, 하이퍼파라미터 | | 모두 LoRA와 같음 (AdamW, paged 8bit 아님) |

`prepare_model_for_kbit_training()`은 쓰지 않는다. norm, 임베딩, lm_head까지 fp32로 올려서
4bit 말고도 LoRA와 달라지는 부분이 생기기 때문이다.

### DoRA가 LoRA와 다른 점 (`dora/train_dora_peft.py`)

```
V' = W0 + (alpha / r) * B A
h  = m * V' / ||V'|| x        m: 출력마다 하나씩 있는 크기 벡터, ||W0||로 초기화
```

| 항목 | LoRA | DoRA |
|---|---|---|
| 학습하는 것 | A, B | A, B (방향) + m (크기) |
| 학습 파라미터 | 56.6M | 57.4M (m이 0.8M) |
| lr | 3e-4 | 1e-4 (DoRA 공식 스크립트 `llama3_8B_DoRA.sh`) |
| 계산 | W0 x + LoRA | 매번 V'의 norm을 다시 구하고, dropout 때문에 W0 계산을 한 번 더 함 (그만큼 느림) |
| 데이터, epoch, 배치, r, alpha, dropout, 대상 층 | | 모두 LoRA와 같음 |

- PEFT의 계산은 공식 코드의 기본값(`dora_simple=True`)과 같다: 역전파에서 ||V'||를 상수로 본다 (논문 4.3절)
- PEFT는 m의 초기값을 기본 모델의 정밀도(bf16)로 구해서 최대 약 0.4% 어긋난다.
  `init_magnitude()`로 fp32에서 다시 구해, 학습이 원래 모델과 같은 상태에서 시작하게 한다
- 위의 "DoRA 코드 / 이 저장소 기본값" 표에 있는 차이(bf16, 마지막 어댑터, greedy 평가 등)는 DoRA 실험에도 그대로 적용된다

### 파인튜닝 없이 평가 (`evaluation/eval_accuracy.py`)

학습 끝의 정답률 평가와 같은 프롬프트, 같은 생성, 같은 채점으로 정답률만 잰다.

```bash
# 원래 Llama-3-8B (파인튜닝 없음). 테스트 22,419개 전체, 25~35분
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy
# 저장한 PEFT 어댑터 (결과는 어댑터 옆 eval/ 폴더에)
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy --adapter outputs/lora-peft-check/peft_adapter
# QLoRA 어댑터는 학습 때와 같은 4bit 기본 모델에 붙인다
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy --load_in_4bit --adapter outputs/qlora-peft-check/peft_adapter
```

원래 모델은 답 형식(`answer1`, `ending2` 등)을 배운 적이 없어서, 형식을 못 지켜 틀린 경우가 섞인다.
보기별 확률을 비교하는 표준 zero-shot 점수(lm-eval-harness 등)와는 다른 값이다.

### 결과 파일

결과는 `outputs/<방법>-<데이터셋>-<대상층>-r<r>/`에 저장된다 (예: `outputs/lora-peft-commonsense-qkvud-r32/`). `--output_dir`로 바꿀 수 있다.

- 어댑터 가중치만: 직접 구현은 `lora_adapter.pt`, PEFT는 `peft_adapter/` (수십~수백 MB)
- `metrics.json`: 학습 파라미터 수, 학습 전후 eval loss, 학습 시간, 최대 GPU 메모리, 어댑터 크기,
  commonsense는 과제별 정답률(`accuracy`)
- `samples.json`: 학습 전후 생성 예시
- `predictions/<과제>.jsonl`: commonsense 테스트셋의 예측과 정답

## 결과

### Commonsense (LLaMA3-8B, 정답률 %)

| 방법 | r | BoolQ | PIQA | SIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | OBQA | 평균 |
|---|---|---|---|---|---|---|---|---|---|---|
| 원래 모델 (파인튜닝 없음, 이 저장소)* | - | 52.9 | 51.1 | 36.1 | 26.1 | 15.9 | 53.8 | 43.0 | 31.0 | 38.7 |
| LoRA (DoRA 논문) | 32 | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | 80.8 |
| DoRA (DoRA 논문) | 32 | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | 85.2 |
| LoRA (PEFT, 이 저장소) | 32 | 71.3 | 85.6 | 79.9 | 91.8 | 83.1 | 83.9 | 71.4 | 82.6 | 81.2 |
| QLoRA (PEFT, 이 저장소) | 32 | 70.6 | 83.9 | 78.8 | 91.9 | 82.2 | 83.8 | 71.8 | 81.4 | 80.5 |
| DoRA (PEFT, 이 저장소) | 32 | 73.9 | 89.7 | 79.2 | 95.3 | 85.9 | 89.8 | 79.9 | 86.0 | 85.0 |
| LoRA (직접 구현, 이 저장소) | 32 | 71.5 | 86.7 | 79.2 | 92.1 | 81.5 | 85.2 | 72.4 | 81.6 | 81.3 |
| QLoRA (직접 구현, 이 저장소) | 32 | 70.0 | 85.9 | 79.3 | 91.4 | 83.4 | 84.0 | 70.5 | 81.8 | 80.8 |
| DoRA (직접 구현, 이 저장소) | 32 | 76.0 | 89.1 | 80.4 | 95.4 | 85.8 | 91.0 | 80.1 | 86.6 | 85.6 |

모두 테스트셋 전체(22,419문제)로 잰 값이다. 이 저장소 행은 같은 프롬프트, greedy 생성, 같은 채점을 쓴다.
직접 구현의 평균은 세 방법 모두 PEFT와 0.6%p 이내로 같은 수준이다. 방법마다 한 번씩만 학습한 값이라 이 정도 차이로 우열을 말할 수는 없다.

\* 원래 모델 행은 참고용이다. 논문에는 이 행이 없다. 원래 모델은 답 형식을 배운 적이 없어서
빈 답(WinoGrande 69%, PIQA 18%, OBQA 23%)과 첫 보기만 고르는 경우(HellaSwag `ending1` 99%,
SIQA `answer1` 96%)가 많고, 보기별 확률을 비교하는 표준 zero-shot 점수와는 다른 값이다.

| 방법 | 학습 시간 | 최대 메모리 (PyTorch) | VRAM (nvidia-smi) | 어댑터 | 학습 파라미터 | eval loss (전 → 후) |
|---|---|---|---|---|---|---|
| LoRA (PEFT) | 16.5시간 (59,335초) | 22.6GB | 23.9GB (24,511MiB) | 216MB | 56.6M (0.70%) | 2.99 → 1.05 |
| QLoRA (PEFT) | 17.0시간 (61,065초) | 12.9GB | 14.3GB (14,669MiB) | 216MB | 56.6M (0.70%) | 3.05 → 1.07 |
| DoRA (PEFT) | 28.0시간 (100,759초) | 22.6GB | 24.3GB (24,875MiB) | 219MB | 57.4M (0.71%) | 2.99 → 1.04 |
| LoRA (직접 구현) | 15.2시간 (54,702초) | 22.6GB | 24.1GB (24,657MiB) | 216MB | 56.6M (0.70%) | 2.99 → 1.06 |
| QLoRA (직접 구현) | 20.8시간 (75,038초) | 12.9GB | - | 216MB | 56.6M (0.70%) | 3.05 → 1.07 |
| DoRA (직접 구현) | 28.0시간 (100,693초) | 22.6GB | 24.5GB (25,083MiB) | 219MB | 57.4M (0.71%) | 2.99 → 1.03 |

L40S 48GB 한 장, 31,932 스텝 기준. 정답률 평가 시간(약 14~18분, QLoRA 직접 구현은 약 48분)은 학습 시간에 넣지 않았다.
- DoRA (PEFT) 학습 시간은 `train_dora_peft.py`의 빠른 계층(`use_fast_layers()`)으로 잰 값이다. 계산식은 PEFT와 같고, 중복 계산만 줄였다
- QLoRA 직접 구현은 PEFT보다 학습이 약 23% 느리다. 4bit를 푸는 계산을 bitsandbytes의 전용 CUDA 코드가 아니라 PyTorch 기본 연산으로 하기 때문으로 보인다 (연산별 시간은 재지 않음)
- 최대 메모리 (PyTorch): 학습 중 텐서에 실제로 할당된 최대값 (`metrics.json`의 `peak_memory_gb`, 1GB = 2^30 바이트)
- VRAM (nvidia-smi): 학습 중 `nvidia-smi`에 보이는 GPU 사용량. PyTorch가 미리 잡아 둔 캐시와
  CUDA 기본 사용량이 더해져 위 값보다 크다. 다른 GPU에서 같은 학습을 돌릴 때 필요한 메모리는 이 값을 본다
  (QLoRA 직접 구현은 본 실험에서 재지 못했다. 짧은 확인 실험 중에는 15,055MiB였다)

## 참고 논문

- Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models
- Dettmers et al., 2023. QLoRA: Efficient Finetuning of Quantized LLMs
- Liu et al., 2024. DoRA: Weight-Decomposed Low-Rank Adaptation

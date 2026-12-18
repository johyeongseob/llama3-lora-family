# llama3-lora-family

LoRA from scratch, QLoRA and DoRA on Llama 3 8B: implementation, memory and accuracy comparison.

- **LoRA**: PEFT 없이 직접 구현 (`lora/lora_scratch.py`)하고, PEFT 결과와 일치하는지 테스트로 검증
- **QLoRA / DoRA**: Hugging Face PEFT + bitsandbytes 사용 (예정, `qlora/`, `dora/`)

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
  eval_accuracy.py           학습 없이 정답률만: 원래 모델, 또는 저장한 PEFT 어댑터
lora/
  lora_scratch.py            LoRA 직접 구현: LoRALinear, inject_lora, merge_lora, save/load
  train_lora_scratch.py      common.load_model() → inject_lora()       → common.run()
  train_lora_peft.py         common.load_model() → LoraConfig + PEFT   → common.run()
qlora/                       (예정)
dora/                        (예정)
tests/
  test_lora.py               작은 랜덤 Llama로 직접 구현 검증 (CPU, 다운로드 없음)
  test_data.py               데이터 처리 검증 (CPU, 다운로드 없음)
  test_common.py             common.py 인자와 보조 함수 검증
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

# 2) 논문 설정 (LLaMA3-8B LoRA: 평균 80.8). 17만 개 × 3 epoch라 10시간 이상 걸린다
CUDA_VISIBLE_DEVICES=1 python -m lora.train_lora_peft
```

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

### 파인튜닝 없이 평가 (`evaluation/eval_accuracy.py`)

학습 끝의 정답률 평가와 같은 프롬프트, 같은 생성, 같은 채점으로 정답률만 잰다.

```bash
# 원래 Llama-3-8B (파인튜닝 없음). 테스트 22,419개 전체, 10~15분
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy
# 저장한 PEFT 어댑터 (결과는 어댑터 옆 eval/ 폴더에)
CUDA_VISIBLE_DEVICES=1 python -u -m evaluation.eval_accuracy --adapter outputs/lora-peft-check/peft_adapter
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
| 원래 모델 (파인튜닝 없음, 이 저장소) | - | | | | | | | | | |
| LoRA (DoRA 논문) | 32 | 70.8 | 85.2 | 79.9 | 91.7 | 84.3 | 84.2 | 71.2 | 79.0 | 80.8 |
| DoRA (DoRA 논문) | 32 | 74.6 | 89.3 | 79.9 | 95.5 | 85.6 | 90.5 | 80.4 | 85.8 | 85.2 |
| LoRA (PEFT, 이 저장소) | 32 | | | | | | | | | |
| QLoRA (PEFT, 이 저장소) | 32 | | | | | | | | | |
| DoRA (PEFT, 이 저장소) | 32 | | | | | | | | | |

## 참고 논문

- Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models
- Dettmers et al., 2023. QLoRA: Efficient Finetuning of Quantized LLMs
- Liu et al., 2024. DoRA: Weight-Decomposed Low-Rank Adaptation

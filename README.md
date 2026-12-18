# llama3-lora-family

LoRA from scratch, QLoRA and DoRA on Llama 3 8B: implementation, memory and accuracy comparison.

- **LoRA**: PEFT 없이 직접 구현 (`lora.py`), PEFT 결과와 일치하는지 테스트로 검증
- **QLoRA / DoRA**: Hugging Face PEFT + bitsandbytes 사용 (예정)

## 구조

```
lora.py            LoRA 직접 구현: LoRALinear, inject_lora, merge_lora, save/load
train_lora.py      Llama 3 8B LoRA 학습 스크립트 (PyTorch 학습 루프)
tests/test_lora.py 작은 랜덤 Llama로 구현 검증 (CPU, 다운로드 없음)
outputs/           학습 결과 (git에 올리지 않음)
```

## LoRA 구현 요약

```
h = W0 x + (alpha / r) * B A x
W0: d x k (고정), A: r x k (Kaiming 초기화), B: d x r (0으로 초기화)
```

- 시작할 때 BA = 0이라 원본 모델과 출력이 같다
- 학습 파라미터는 층마다 r * (d + k)개
- 학습 후 W = W0 + (alpha / r) BA로 병합하면 추론 비용이 원본과 같다

## 준비

1. Hugging Face에서 `meta-llama/Meta-Llama-3-8B` 접근 승인을 받고 로그인
   ```bash
   huggingface-cli login
   ```
2. 패키지 설치 (PyTorch는 GPU의 CUDA 버전에 맞게 먼저 설치)
   ```bash
   pip install -r requirements.txt
   ```
3. 구현 검증
   ```bash
   python -m pytest tests/ -q
   ```

## 실행 (L40S 48GB 한 장 기준)

```bash
# LoRA 논문 설정: Wq, Wv
python train_lora.py --targets q_proj,v_proj --r 16 --alpha 32 --output_dir outputs/lora-qv-r16

# QLoRA 논문 설정: 모든 선형층
python train_lora.py --targets all-linear --r 16 --alpha 32 --output_dir outputs/lora-all-r16
```

각 실행은 `outputs/<이름>/`에 다음을 저장한다.

- `lora_adapter.pt`: 어댑터 가중치만 (수십 MB)
- `metrics.json`: 학습 파라미터 수, 학습 전후 eval loss, 학습 시간, 최대 GPU 메모리
- `samples.json`: 학습 전후 생성 예시

## 결과

| 방법 | 대상 층 | r | 학습 파라미터 | eval loss (전 → 후) | 최대 메모리 | 학습 시간 |
|---|---|---|---|---|---|---|
| LoRA (직접 구현) | q, v | 16 | | | | |
| LoRA (직접 구현) | all-linear | 16 | | | | |
| QLoRA (PEFT) | all-linear | 16 | | | | |
| DoRA (PEFT) | all-linear | 16 | | | | |

데이터: `yahma/alpaca-cleaned`에서 학습 2,000개, 평가 200개 (seed 42).

## 참고 논문

- Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models
- Dettmers et al., 2023. QLoRA: Efficient Finetuning of Quantized LLMs
- Liu et al., 2024. DoRA: Weight-Decomposed Low-Rank Adaptation

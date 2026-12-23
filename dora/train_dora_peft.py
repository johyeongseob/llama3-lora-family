"""DoRA with Hugging Face PEFT (Liu et al., 2024).

    V' = W0 + (lora_alpha / r) * B A
    h  = m * V' / ||V'|| x             W0 frozen (bf16); A, B and the magnitude m trained (fp32)

||V'|| and m have one value per output feature (per row of the PyTorch weight), and m starts at ||W0||,
so training starts from the base model, like LoRA.

What is specific to this method (everything else is the same as lora/train_lora_peft.py):
    1. learning rate 1e-4, the official setting for LLaMA3-8B DoRA
       (NVlabs/DoRA commonsense_reasoning/llama3_8B_DoRA.sh; LoRA uses 3e-4)
    2. LoraConfig(use_dora=True). PEFT computes the same thing as the official code (dora_simple=True):
       ||V'|| is treated as a constant in backward (paper section 4.3), and dropout is applied
       to the input of everything DoRA adds on top of W0 x
    3. init_magnitude(): m recomputed in fp32 (see below)
    4. use_fast_layers(): the same DoRA formula with three slow steps of PEFT made cheaper (see below)
Each step still builds V' and its norm for every target layer, and with dropout runs W0 a
second time, so a step is slower than LoRA.

Run from the repository root:
    # DoRA paper setting (commonsense, LLaMA3-8B DoRA: average 85.2)
    CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft
    # short check first (2,000 examples, 1 epoch, 100 test examples per task)
    CUDA_VISIBLE_DEVICES=1 python -m dora.train_dora_peft \
        --num_train 2000 --epochs 1 --warmup_steps 10 --eval_limit 100 --save_every 0 \
        --output_dir outputs/dora-peft-check
"""

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.dora import DoraLinearLayer

import common


class FastDoraLinearLayer(DoraLinearLayer):
    """PEFT's DoRA layer with three steps made cheaper. The formula and the parameters are unchanged.

    1. B A is one matrix product. PEFT pushes an identity matrix (in_features x in_features) through
       A and B instead, which is only needed for FSDP.
    2. With dropout, W0 is multiplied a second time, with dropout(x). PEFT does that in fp32; here it
       runs in the base model's dtype (bf16), like the first W0 x. Only the rounding differs.
    3. ||V'|| is computed once and reused until A or B changes. PEFT recomputes it in every forward:
       twice per training step (gradient checkpointing) and for every generated token.
    V', its norm, A, B and m stay in fp32.
    """

    _norm_key = None  # which W0, A, B the stored norm belongs to
    _norm = None

    @torch.no_grad()  # ||V'|| is a constant in backward
    def current_norm(self, base_layer, lora_A, lora_B, scaling):
        # PyTorch raises _version at every in-place change (optimizer step, loading an adapter)
        weights = (base_layer.weight, lora_A.weight, lora_B.weight)
        key = (scaling, *((id(w), w._version) for w in weights))
        if key != self._norm_key:
            self._norm = self.get_weight_norm(
                weight=base_layer.weight.float(), lora_weight=self.get_lora_weight(lora_A, lora_B), scaling=scaling)
            self._norm_key = key
        return self._norm

    def get_lora_weight(self, lora_A, lora_B, adapter_name=None):
        return lora_B.weight @ lora_A.weight

    def forward(self, x, *, lora_A, lora_B, scaling, base_layer, base_result=None, adapter_name="default"):
        """What DoRA adds on top of W0 x (same as PEFT's forward, apart from the steps above)."""
        s = self.weight / self.current_norm(base_layer, lora_A, lora_B, scaling)  # m / ||V'||
        if base_result is None:  # training with dropout; otherwise PEFT passes the W0 x it already has
            base_result = base_layer(x.to(base_layer.weight.dtype))
        if base_layer.bias is not None:
            base_result = base_result - base_layer.bias
        return (s - 1) * base_result + s * lora_B(lora_A(x)) * scaling


def use_fast_layers(model) -> int:
    """Switch every DoRA layer of the model to FastDoraLinearLayer; returns how many.

    Only the class of the existing layers changes, so parameters and the saved adapter stay the same
    as PEFT's. For bf16 / fp32 base weights, not 4-bit.
    """
    count = 0
    for module in model.modules():
        if type(module) is DoraLinearLayer:
            module.__class__ = FastDoraLinearLayer
            count += 1
    return count


@torch.no_grad()
def init_magnitude(model) -> int:
    """Set every DoRA magnitude to ||W0|| computed in fp32; returns the number of DoRA layers.

    PEFT computes it in the base model's dtype. In bf16 that rounds m by up to ~0.4%, while the
    norm in forward is fp32, so m / ||W0|| would not be 1 and the model would not start as W0.
    Call it right after get_peft_model(), while B = 0. For bf16 / fp32 base weights, not 4-bit.
    """
    count = 0
    for module in model.modules():
        for dora_layer in getattr(module, "lora_magnitude_vector", {}).values():
            weight = module.get_base_layer().weight.float()
            dora_layer.weight.data = torch.linalg.norm(weight, dim=1)
            count += 1
    return count


def main():
    args = common.parse_args(method_tag="dora-peft", lr=1e-4)
    common.set_seed(args.seed)

    # 1. Model in bf16
    model, tokenizer = common.load_model(args)

    # 2. DoRA via PEFT: the LoRA config + use_dora
    config = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=common.peft_targets(args.targets),
        use_dora=True,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    print(f"DoRA layers: {init_magnitude(model)} (fast: {use_fast_layers(model)})")
    model.print_trainable_parameters()

    # 3. Train, measure, save
    common.run(model, tokenizer, args, method="DoRA (PEFT)", save_adapter=common.save_peft_adapter)


if __name__ == "__main__":
    main()

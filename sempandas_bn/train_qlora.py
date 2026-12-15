"""Step 4: QLoRA fine-tuning of Qwen2.5-Coder-3B-Instruct on SemPandas-BN-Train (Dettmers et al., 2023).

4-bit NF4 base + double quantization, bf16 compute, LoRA r=16 on all linear projections.
Loss is computed on the answer (code) tokens only. Training/eval loss is logged and
saved to results/train_log_seed<S>.json.
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback,
                          TrainingArguments)

from common import DATA, MODELS, RESULTS, STUDENT, STUDENT_REV, get_logger, read_jsonl
from prompts import build_messages, code_block, describe_table

MAX_LEN = 1536


def build_examples(items, tok, descs):
    out, skipped = [], 0
    for it in items:
        msgs = build_messages(descs[it["csv"]], it["question"])
        p_txt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        f_txt = tok.apply_chat_template(msgs + [{"role": "assistant", "content": code_block(it["code"])}],
                                        tokenize=False)
        prompt_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        full_ids = tok(f_txt, add_special_tokens=False)["input_ids"]
        if full_ids[:len(prompt_ids)] != prompt_ids:
            skipped += 1
            continue
        if len(full_ids) > MAX_LEN:
            skipped += 1
            continue
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        out.append({"input_ids": full_ids, "labels": labels})
    return out, skipped


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        lab[i, :L] = torch.tensor(b["labels"])
        att[i, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


class LogCB(TrainerCallback):
    def __init__(self, log, history):
        self.log, self.history = log, history

    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            row = {"step": state.global_step, "epoch": round(state.epoch or 0, 3), **logs}
            self.history.append(row)
            self.log.info("train %s", json.dumps(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=2)
    args = ap.parse_args()
    log = get_logger(f"04_train_qlora_seed{args.seed}")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(STUDENT, revision=STUDENT_REV)
    train = read_jsonl(DATA / "train.jsonl")
    dev = read_jsonl(DATA / "dev.jsonl")
    descs = {it["csv"]: describe_table(it["csv"]) for it in train + dev}
    tr, s1 = build_examples(train, tok, descs)
    dv, s2 = build_examples(dev, tok, descs)
    log.info("train examples %d (skipped %d too long), dev %d (skipped %d)", len(tr), s1, len(dv), s2)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(STUDENT, revision=STUDENT_REV, quantization_config=bnb,
                                                 torch_dtype=torch.bfloat16, device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("trainable params %d / %d (%.2f%%)", trainable, total, 100 * trainable / total)

    out_dir = MODELS / f"qlora_seed{args.seed}"
    total_steps = max(1, int(np.ceil(len(tr) / 16) * args.epochs))
    warmup = max(1, int(0.05 * total_steps))  # 5% linear warmup
    targs = TrainingArguments(
        output_dir=str(out_dir / "ckpt"), num_train_epochs=args.epochs, per_device_train_batch_size=8,
        gradient_accumulation_steps=2, per_device_eval_batch_size=8, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_steps=warmup, weight_decay=0.0, bf16=True, logging_steps=5,
        eval_strategy="epoch", save_strategy="no", seed=args.seed, report_to=[],
        gradient_checkpointing=True, remove_unused_columns=False, optim="paged_adamw_8bit")
    history = []
    trainer = Trainer(model=model, args=targs, train_dataset=tr, eval_dataset=dv,
                      data_collator=lambda b: collate(b, tok.pad_token_id or tok.eos_token_id),
                      callbacks=[LogCB(log, history)])
    t0 = time.time()
    trainer.train()
    mins = (time.time() - t0) / 60
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    json.dump({"seed": args.seed, "minutes": round(mins, 1), "n_train": len(tr), "n_dev": len(dv),
               "trainable_params": trainable, "history": history},
              open(RESULTS / f"train_log_seed{args.seed}.json", "w"), indent=2)
    log.info("DONE training seed %d in %.1f min, adapter saved to %s", args.seed, mins, out_dir)


if __name__ == "__main__":
    main()

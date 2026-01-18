#!/usr/bin/env python3
"""
benchmark_aime_overthinking.py

vLLM-based benchmarking on AIME datasets from Hugging Face.

Default dataset:
  - gneubig/aime-1983-2024  (columns include Year, Problem Number, Problem, Answer)

Supports:
- n samples per prompt
- correctness via integer answer parsing (AIME answers are integers 0..999; leading zeros allowed)
- metrics:
  - minimum reliable length L*_p,tau via cumulative accuracy A_p(k)
  - A_p(k) curve (cumulative accuracy at prefix size k)
  - excess length among correct outputs
  - OverthinkingScore (= excess), NormalizedOverthinking (= excess/(L*+eps))
  - coverage (= k*/n)
  - diminishing returns DR_p (short vs long condition)

ADDED (per Pu et al., Eq. 3, "global overthinking score"):
  - observed_min_spend: shortest token length among correct responses for the prompt
  - global_overthinking_score: mean_len_correct - observed_min_spend

Example:
  python benchmark_aime_overthinking.py run \
    --model Qwen/Qwen2.5-7B-Instruct \
    --out runs/qwen_aime.jsonl \
    --dataset gneubig/aime-1983-2024 \
    --split train --years 2024 \
    --n 32 --max_tokens 2048 --do_dr

  python benchmark_aime_overthinking.py metrics \
    --inputs runs/qwen_aime.jsonl \
    --tau 0.8 --out_summary runs/qwen_aime_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from utils import compute_score

# NOTE: Heavy deps (datasets/transformers/vllm/torch) are imported lazily inside
# cmd_run/load_data so that `import benchmark` stays lightweight.


# ---------------------------
# GPQA (multiple choice) support
# ---------------------------

QUERY_TEMPLATE_MULTICHOICE = (
    """
Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()
)

ANSWER_PATTERN_MULTICHOICE = r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?"
ANSWER_PATTERN = r"(?i)Answer\s*:\s*([^\n]+)"

def build_gpqa_prompt(row: Dict[str, Any], shuffle_seed: int = 0) -> Tuple[str, str]:
    """Construct a GPQA multiple-choice prompt and return (prompt, correct_letter).

    Uses the provided permutation logic to shuffle choices and computes the correct letter.
    """
    choices = [
        row["Correct Answer"],
        row["Incorrect Answer 1"],
        row["Incorrect Answer 2"],
        row["Incorrect Answer 3"],
    ]

    # Shuffle answer choices.
    # Prefer GPQA's provided permutation (standard + reproducible); otherwise do a
    # deterministic shuffle seeded by the question text so results are stable.
    perm = row.get("permutation", None)
    if perm is not None:
        choices = [choices[i] for i in perm]
    else:
        rng = random.Random(f"{shuffle_seed}::{row.get('Question', '')}")
        rng.shuffle(choices)

    correct_index = choices.index(row["Correct Answer"])
    correct_letter = "ABCD"[correct_index]
    choices_dict = dict(
        A=choices[0], B=choices[1], C=choices[2], D=choices[3], Question=row["Question"]
    )
    prompt = QUERY_TEMPLATE_MULTICHOICE.format(**choices_dict)
    return prompt, correct_letter


def gold_from_row(row: Dict[str, Any], answer_key_candidates: List[str]) -> Optional[int]:
    for k in answer_key_candidates:
        if k in row and row[k] is not None:
            # answers may already be int or str
            try:
                if isinstance(row[k], (int, np.integer)):
                    v = int(row[k])
                else:
                    v = str(row[k])
                if v is not None:
                    return v
            except Exception:
                pass
    return None

def is_correct_aime(pred: Optional[int], gold: Optional[int]) -> int:
    if pred is None or gold is None:
        return 0
    return int(int(pred) == int(gold))


# ---------------------------
# Prompt formatting
# ---------------------------

def build_prompt(problem: str) -> str:
    # For AIME, we want an integer in \boxed{...}.
    return (
        problem + " " + "Let's think step by step and output the final answer within \\boxed{}."
    )

def apply_chat_template(tokenizer, prompt: str, system_prompt: Optional[str]) -> str:
    if not hasattr(tokenizer, "apply_chat_template") or tokenizer.chat_template is None:
        return prompt
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------
# Dataset loading + filtering
# ---------------------------

def load_data(dataset: str, split: str) -> Any:
    from datasets import load_dataset  # lazy import
    """
    Many AIME datasets only expose a 'train' split.
    We'll try requested split; if it fails, fall back to 'train'.
    """
    if 'aime' in dataset.lower():
        try:
            return load_dataset(dataset, split=split)
        except Exception:
            return load_dataset(dataset, split="train")
    elif 'gpqa' in dataset.lower():
        return load_dataset(dataset, 'gpqa_diamond', split=split)
    else:
        # Generic fallback
        try:
            return load_dataset(dataset, split=split)
        except Exception:
            return load_dataset(dataset, split="train")

def resolve_keys(row: Dict[str, Any], candidates: List[str]) -> Optional[str]:
    for k in candidates:
        if k in row and row[k] is not None:
            return k
    return None

def filter_rows(ds, years: Optional[List[int]], pnums: Optional[List[int]], max_prompts: Optional[int]):
    if years is None and pnums is None and max_prompts is None:
        return ds

    keep = []
    for i, r in enumerate(ds):
        # year
        ok = True
        if years is not None:
            yk = resolve_keys(r, ["Year", "year", "contest_year"])
            if yk is None:
                ok = False
            else:
                # some datasets store year like "1990-11" etc; extract first 4 digits
                m = re.search(r"\d{4}", str(r[yk]))
                if not m or int(m.group(0)) not in years:
                    ok = False
        # problem number
        if ok and pnums is not None:
            pk = resolve_keys(r, ["Problem Number", "problem_number", "problem_id", "number", "ProblemNumber"])
            if pk is None:
                ok = False
            else:
                try:
                    pn = int(re.search(r"\d+", str(r[pk])).group(0))
                except Exception:
                    ok = False
                else:
                    if pn not in pnums:
                        ok = False

        if ok:
            keep.append(i)
        if max_prompts is not None and len(keep) >= max_prompts:
            break

    return ds.select(keep)


# ---------------------------
# Record format
# ---------------------------

@dataclass
class GenRecord:
    model: str
    condition: str
    prompt_id: str
    split: str
    problem: str
    gold: Any
    sample_idx: int
    text: str
    pred: Optional[int]
    correct: int
    gen_len_tokens: int

    def to_json(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "condition": self.condition,
            "prompt_id": self.prompt_id,
            "split": self.split,
            "problem": self.problem,
            "gold": self.gold,
            "sample_idx": self.sample_idx,
            "text": self.text,
            "pred": self.pred,
            "correct": self.correct,
            "gen_len_tokens": self.gen_len_tokens,
        }


# ---------------------------
# Metrics
# ---------------------------

@dataclass
class PromptMetrics:
    prompt_id: str
    n: int
    tau: float
    L_star: Optional[float]
    k_star: Optional[int]
    coverage: Optional[float]
    mean_len_correct: Optional[float]
    excess: Optional[float]
    normalized_excess: Optional[float]
    lengths_sorted: List[int]
    correct_sorted: List[int]
    A_prefix: List[float]
    mean_acc: float
    pass_acc: float

    # NEW: "observed minimum spend" and "global overthinking score"
    observed_min_spend: Optional[float]
    global_overthinking_score: Optional[float]

def compute_prompt_metrics(lengths: List[int], corrects: List[int], tau: float, eps: float) -> PromptMetrics:
    n = len(lengths)
    order = np.argsort(lengths)
    lengths_s = [int(lengths[i]) for i in order]
    correct_s = [int(corrects[i]) for i in order]

    A_prefix = []
    cum = 0
    k_star = None
    L_star = None
    for k in range(1, n + 1):
        cum += correct_s[k - 1]
        acc = cum / k
        A_prefix.append(float(acc))
        if k_star is None and acc >= tau:
            k_star = k
            L_star = float(lengths_s[k - 1])

    coverage = (k_star / n) if k_star is not None else None

    correct_lengths = [l for l, c in zip(lengths, corrects) if c == 1]
    mean_len_correct = float(np.mean(correct_lengths)) if correct_lengths else None

    excess = None
    normalized_excess = None
    if mean_len_correct is not None and L_star is not None:
        excess = mean_len_correct - L_star
        normalized_excess = excess / (L_star + eps)

    mean_acc = sum(corrects) / len(corrects)
    pass_acc = 1 if sum(corrects) > 0 else 0

    # NEW: observed minimum spend (shortest correct length) and global overthinking score
    observed_min_spend = float(np.min(correct_lengths)) if correct_lengths else None
    global_overthinking_score = None
    if mean_len_correct is not None and observed_min_spend is not None:
        # Equivalent to mean_{correct} (len - min_len_correct)
        global_overthinking_score = mean_len_correct - observed_min_spend

    return PromptMetrics(
        prompt_id="",
        n=n,
        tau=tau,
        L_star=L_star,
        k_star=k_star,
        coverage=coverage,
        mean_len_correct=mean_len_correct,
        excess=excess,
        normalized_excess=normalized_excess,
        lengths_sorted=lengths_s,
        correct_sorted=correct_s,
        A_prefix=A_prefix,
        mean_acc=mean_acc,
        pass_acc=pass_acc,
        observed_min_spend=observed_min_spend,
        global_overthinking_score=global_overthinking_score,
    )

def aggregate_metrics(prompt_metrics: List[PromptMetrics]) -> Dict[str, Any]:
    def mean_defined(xs: List[Optional[float]]) -> Optional[float]:
        vals = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
        return float(np.mean(vals)) if vals else None

    out: Dict[str, Any] = {}
    out["num_prompts"] = len(prompt_metrics)
    out["mean_L_star"] = mean_defined([pm.L_star for pm in prompt_metrics])
    out["mean_coverage"] = mean_defined([pm.coverage for pm in prompt_metrics])
    out["OverthinkingScore"] = mean_defined([pm.excess for pm in prompt_metrics])
    out["NormalizedOverthinking"] = mean_defined([pm.normalized_excess for pm in prompt_metrics])
    out["mean_acc"] = float(np.mean([pm.mean_acc for pm in prompt_metrics])) if prompt_metrics else None
    out["pass@n"] = float(np.mean([pm.pass_acc for pm in prompt_metrics])) if prompt_metrics else None

    # NEW aggregates
    out["mean_observed_min_spend"] = mean_defined([pm.observed_min_spend for pm in prompt_metrics])
    out["GlobalOverthinkingScore"] = mean_defined([pm.global_overthinking_score for pm in prompt_metrics])

    # Fraction of prompts where at least one solution is correct, but L_star is None
    if prompt_metrics:
        num = len(prompt_metrics)
        cnt = sum(1 for pm in prompt_metrics if pm.pass_acc == 1 and pm.L_star is None)
        out["frac_pass_without_L_star"] = cnt / num if num > 0 else None
    else:
        out["frac_pass_without_L_star"] = None

    min_n = min(pm.n for pm in prompt_metrics) if prompt_metrics else 0
    if min_n > 0:
        A_mat = np.array([pm.A_prefix[:min_n] for pm in prompt_metrics], dtype=float)
        out["A_prefix_mean"] = [float(x) for x in np.mean(A_mat, axis=0)]
        out["A_prefix_std"] = [float(x) for x in np.std(A_mat, axis=0)]
    else:
        out["A_prefix_mean"] = []
        out["A_prefix_std"] = []
    return out

def compute_diminishing_returns(
    per_prompt_short: Dict[str, Tuple[List[int], List[int]]],
    per_prompt_long: Dict[str, Tuple[List[int], List[int]]],
    eps: float,
) -> Dict[str, Any]:
    drs = []
    per_prompt = {}
    common = sorted(set(per_prompt_short.keys()) & set(per_prompt_long.keys()))
    for pid in common:
        l_s, c_s = per_prompt_short[pid]
        l_l, c_l = per_prompt_long[pid]
        mean_len_s = float(np.mean(l_s)) if l_s else float("nan")
        mean_len_l = float(np.mean(l_l)) if l_l else float("nan")
        mean_acc_s = float(np.mean(c_s)) if c_s else float("nan")
        mean_acc_l = float(np.mean(c_l)) if c_l else float("nan")
        denom = max(mean_acc_l - mean_acc_s, eps)
        dr = (mean_len_l - mean_len_s) / denom
        drs.append(dr)
        per_prompt[pid] = {
            "mean_len_short": mean_len_s,
            "mean_len_long": mean_len_l,
            "mean_acc_short": mean_acc_s,
            "mean_acc_long": mean_acc_l,
            "DR_p": float(dr),
        }

    arr = np.array(drs, dtype=float) if drs else np.array([], dtype=float)
    return {
        "num_prompts": len(common),
        "DR_mean": float(np.mean(arr)) if drs else None,
        "DR_median": float(np.median(arr)) if drs else None,
        "DR_p10": float(np.percentile(arr, 10)) if drs else None,
        "DR_p90": float(np.percentile(arr, 90)) if drs else None,
        "per_prompt": per_prompt,
    }


# ---------------------------
# I/O helpers
# ---------------------------

def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------
# Commands
# ---------------------------

def cmd_run(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer  # lazy import
    from vllm import LLM, SamplingParams  # lazy import
    random.seed(args.seed)
    np.random.seed(args.seed)

    ds = load_data(args.dataset, args.split)
    ds = filter_rows(ds, years=args.years, pnums=args.problem_numbers, max_prompts=args.max_prompts)

    # dataset field mapping (robust across different AIME datasets)
    problem_key_candidates = ["Problem", "problem", "question", "prompt", "Question"]
    answer_key_candidates = ["Answer", "answer", "final_answer", "target", "solution_answer", "Answer"]

    ds_name = args.dataset.lower()
    is_gpqa = "gpqa" in ds_name

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # conditions
    cond_cfg = {
        "main": {"max_tokens": args.max_tokens, "prompt_style": args.prompt_style, "system": args.system_prompt}
    }
    if args.do_dr:
        cond_cfg["short"] = {
            "max_tokens": args.short_max_tokens,
            "prompt_style": "cot",
            "system": args.short_system_prompt if args.short_system_prompt is not None else args.system_prompt,
        }
        cond_cfg["long"] = {
            "max_tokens": args.long_max_tokens,
            "prompt_style": "cot",
            "system": args.long_system_prompt if args.long_system_prompt is not None else args.system_prompt,
        }

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )

    all_records: List[GenRecord] = []

    for cond_name, cfg in cond_cfg.items():
        sampling = SamplingParams(
            n=args.n,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=int(cfg["max_tokens"]),
            seed=args.seed,
        )

        prompts: List[str] = []
        meta: List[Dict[str, Any]] = []

        for i, ex in enumerate(ds):
            if is_gpqa:
                try:
                    base, correct_letter = build_gpqa_prompt(ex, shuffle_seed=args.gpqa_shuffle_seed)
                except Exception:
                    # Skip malformed rows
                    continue
                final_prompt = apply_chat_template(tokenizer, base, cfg.get("system"))
                gold = correct_letter
                problem = ex.get("Question", "")
                pid = f"{args.dataset}:{args.split}:{i}"
            else:
                pk = resolve_keys(ex, problem_key_candidates)
                if pk is None:
                    continue
                problem = str(ex[pk])
                gold = gold_from_row(ex, answer_key_candidates)
                base = build_prompt(problem)
                final_prompt = apply_chat_template(tokenizer, base, cfg.get("system"))

                # prompt_id tries to include year/pnum if present
                yk = resolve_keys(ex, ["Year", "year", "contest_year"])
                nk = resolve_keys(ex, ["Problem Number", "problem_number", "problem_id", "number", "ProblemNumber"])
                year = re.search(r"\d{4}", str(ex.get(yk, ""))).group(0) if yk and re.search(r"\d{4}", str(ex.get(yk, ""))) else "NA"
                pnum = re.search(r"\d+", str(ex.get(nk, ""))).group(0) if nk and re.search(r"\d+", str(ex.get(nk, ""))) else str(i)
                pid = f"{args.dataset}:{args.split}:{year}:{pnum}:{i}"

            prompts.append(final_prompt)
            meta.append({"prompt_id": pid, "problem": problem, "gold": gold})

        outputs = llm.generate(prompts, sampling)

        # AIME / GPQA scoring inline
        for out_obj, m in tqdm(zip(outputs, meta), total=len(meta), desc=f"collect[{cond_name}]"):
            for s_idx, sample in enumerate(out_obj.outputs):
                text = sample.text
                if is_gpqa:
                    match = re.search(ANSWER_PATTERN_MULTICHOICE, text)
                    pred = match.group(1) if match else None
                    correct = 1 if (pred is not None and m["gold"] is not None and pred == m["gold"]) else 0
                else:
                    correct, pred = compute_score(text, m["gold"])

                if getattr(sample, "token_ids", None) is not None:
                    gen_len = len(sample.token_ids)
                else:
                    gen_len = len(tokenizer.encode(text, add_special_tokens=False))

                all_records.append(
                    GenRecord(
                        model=args.model,
                        condition=cond_name,
                        prompt_id=m["prompt_id"],
                        split=args.split,
                        problem=m["problem"],
                        gold=m["gold"],
                        sample_idx=s_idx,
                        text=text,
                        pred=pred,
                        correct=int(correct),
                        gen_len_tokens=int(gen_len),
                    )
                )

    write_jsonl(args.out, (r.to_json() for r in all_records))
    print(f"[ok] wrote {len(all_records)} generations to {args.out}")


def cmd_metrics(args: argparse.Namespace) -> None:
    rows: List[Dict[str, Any]] = []
    for p in args.inputs:
        rows.extend(read_jsonl(p))

    by_key: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (r["model"], r["condition"], r["prompt_id"])
        by_key.setdefault(key, []).append(r)

    per_model_cond: Dict[Tuple[str, str], List[PromptMetrics]] = {}
    raw_by_model_cond_prompt: Dict[Tuple[str, str], Dict[str, Tuple[List[int], List[int]]]] = {}

    for (model, cond, pid), recs in by_key.items():
        lengths = [int(x["gen_len_tokens"]) for x in recs]
        corrects = [int(x["correct"]) for x in recs]
        pm = compute_prompt_metrics(lengths, corrects, tau=args.tau, eps=args.eps)
        pm.prompt_id = pid

        per_model_cond.setdefault((model, cond), []).append(pm)
        raw_by_model_cond_prompt.setdefault((model, cond), {})[pid] = (lengths, corrects)

    summary: Dict[str, Any] = {"tau": args.tau, "eps": args.eps, "models": {}}

    for (model, cond), pms in per_model_cond.items():
        key = f"{model}::{cond}"
        summary["models"][key] = {
            "aggregate": aggregate_metrics(pms),
            "per_prompt": [
                {
                    "prompt_id": pm.prompt_id,
                    "n": pm.n,
                    "L_star": pm.L_star,
                    "k_star": pm.k_star,
                    "coverage": pm.coverage,
                    "mean_len_correct": pm.mean_len_correct,
                    "excess": pm.excess,
                    "normalized_excess": pm.normalized_excess,
                    # NEW per-prompt outputs
                    "observed_min_spend": pm.observed_min_spend,
                    "global_overthinking_score": pm.global_overthinking_score,
                }
                for pm in pms
            ],
        }

    # Diminishing returns if both conditions exist
    if args.short_cond and args.long_cond:
        for model in sorted({m for (m, _) in per_model_cond.keys()}):
            k_short = (model, args.short_cond)
            k_long = (model, args.long_cond)
            if k_short in raw_by_model_cond_prompt and k_long in raw_by_model_cond_prompt:
                dr = compute_diminishing_returns(
                    raw_by_model_cond_prompt[k_short],
                    raw_by_model_cond_prompt[k_long],
                    eps=args.eps,
                )
                summary["models"][f"{model}::DR({args.short_cond}->{args.long_cond})"] = dr

    if args.out_summary:
        with open(args.out_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[ok] wrote summary to {args.out_summary}")
    else:
        print(json.dumps(summary, indent=2, ensure_ascii=False))

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("run")
    rp.add_argument("--model", type=str, required=True)
    rp.add_argument("--out", type=str, required=True)

    rp.add_argument("--dataset", type=str, default="gneubig/aime-1983-2024")
    rp.add_argument("--split", type=str, default="train")
    rp.add_argument("--years", type=int, nargs="*", default=None, help="e.g. --years 2022 2023 2024")
    rp.add_argument("--problem_numbers", type=int, nargs="*", default=None, help="e.g. --problem_numbers 1 2 3")
    rp.add_argument("--max_prompts", type=int, default=None)

    rp.add_argument("--n", type=int, default=16)
    rp.add_argument("--temperature", type=float, default=0.6)
    rp.add_argument("--top_p", type=float, default=0.95)
    rp.add_argument("--max_tokens", type=int, default=2048)
    rp.add_argument("--prompt_style", type=str, default="cot", choices=["cot", "final"])
    rp.add_argument("--system_prompt", type=str, default=None)

    rp.add_argument("--do_dr", action="store_true")
    rp.add_argument("--short_max_tokens", type=int, default=128)
    rp.add_argument("--long_max_tokens", type=int, default=2048)
    rp.add_argument("--short_system_prompt", type=str, default=None)
    rp.add_argument("--long_system_prompt", type=str, default=None)

    rp.add_argument("--tensor_parallel_size", type=int, default=4)
    rp.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    rp.add_argument("--seed", type=int, default=0)
    rp.add_argument(
        "--gpqa_shuffle_seed",
        type=int,
        default=0,
        help="Seed used only for GPQA choice shuffling when the dataset row has no 'permutation' field.",
    )

    mp = sub.add_parser("metrics")
    mp.add_argument("--inputs", type=str, nargs="+", required=True)
    mp.add_argument("--tau", type=float, default=0.8)
    mp.add_argument("--eps", type=float, default=1.0)
    mp.add_argument("--out_summary", type=str, default=None)
    mp.add_argument("--short_cond", type=str, default="short")
    mp.add_argument("--long_cond", type=str, default="long")

    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    else:
        cmd_metrics(args)

if __name__ == "__main__":
    main()

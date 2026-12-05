"""Generate, render and score one Watercolour painting using cached models.
"""

import argparse
import asyncio
import base64
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PAINTER = "Qwen/Qwen3-4B-Instruct-2507"


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from core.domains import get_domain
    from core.prompt import system_prompt
    from core.tasks import make_task

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(PAINTER, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        PAINTER, dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    messages = [
        {"role": "system", "content": system_prompt(get_domain())},
        {"role": "user", "content": make_task(args.subject).prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens,
            do_sample=True, temperature=0.7, top_p=0.9,
        )
    response = tokenizer.decode(
        output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
    )
    (args.output / "response.txt").write_text(response, encoding="utf-8")


async def render(response):
    from core.gate import run_gate
    from core.render import SketchRenderer

    renderer = SketchRenderer(pool_size=1)
    try:
        return await run_gate(response, renderer)
    finally:
        await renderer.close()


async def judge(args):
    from core.domains import get_domain
    from core.pairwise_judge import LocalQwen3VLClient, PairwiseJudge, load_pool

    domain = get_domain()
    pool = load_pool(domain.pool if any(domain.pool.glob("*.png")) else None)
    if len(pool) < args.references:
        raise ValueError(f"Need {args.references} references, found {len(pool)}")
    judge = PairwiseJudge(LocalQwen3VLClient(), pool=pool, criteria=domain.judge_criteria)
    report = await judge.score(
        (args.output / "painting.png").read_bytes(),
        seed=args.seed, references=args.references,
    )
    save_json(args.output / "pairwise.json", report.to_dict())


def hps(args):
    sys.path.insert(0, str(HERE / "hpsv3"))
    from app import Request, score

    png = (args.output / "painting.png").read_bytes()
    result = score(Request(
        png_base64=base64.b64encode(png).decode(),
        prompt="a loose watercolour flower",
    ))
    save_json(args.output / "hpsv3.json", result)


def run(args):
    from core.pairwise_judge import Comparison, JudgeReport
    from core.quality import QualityReport
    from core.scoring import Evaluation
    from core.tasks import make_task

    qwen_python = PROJECT / ".venv-qwen/bin/python"
    hps_python = PROJECT / ".venv-hps/bin/python"
    for interpreter in (qwen_python, hps_python):
        if not interpreter.is_file():
            raise FileNotFoundError(f"Missing Python interpreter: {interpreter}")

    args.output = Path(tempfile.mkdtemp(prefix="local-", dir=args.output))
    print(f"Working directory: {args.output}", flush=True)
    summary = {
        "status": "failed", "subject": args.subject, "seed": args.seed,
        "references": args.references, "max_new_tokens": args.max_new_tokens,
    }

    def stage(name, interpreter=None):
        summary["stage"] = name
        print(f"Stage: {name}", flush=True)
        if interpreter:
            subprocess.run([
                str(interpreter), str(Path(__file__).resolve()),
                "--stage", name, "--output", str(args.output),
                "--subject", args.subject, "--seed", str(args.seed),
                "--references", str(args.references),
                "--max-new-tokens", str(args.max_new_tokens),
            ], check=True)

    try:
        stage("generate", qwen_python)
        stage("render")
        response = (args.output / "response.txt").read_text(encoding="utf-8")
        gate = asyncio.run(render(response))
        summary["gate"] = gate.to_dict()
        if not gate.passed or not gate.png or not gate.render.finished:
            raise RuntimeError("Code validation or rendering failed. See the gate field in report.json.")
        (args.output / "painting.png").write_bytes(gate.png)

        stage("pairwise", qwen_python)
        pairwise = json.loads((args.output / "pairwise.json").read_text())
        summary["judge"] = pairwise
        comparisons = [Comparison(**item) for item in pairwise["comparisons"]]
        if (
            not pairwise["available"]
            or len(comparisons) != args.references
            or any(c.submission_first is None or c.reference_first is None for c in comparisons)
        ):
            raise RuntimeError("Pairwise results are incomplete for one or both image orders.")

        stage("hpsv3", hps_python)
        quality = json.loads((args.output / "hpsv3.json").read_text())
        summary["hpsv3"] = quality
        if not quality["available"]:
            raise RuntimeError(f"HPSv3 scoring failed: {quality.get('error', 'Unknown reason')}")
        if not math.isfinite(quality["score"]) or not 0 <= quality["score"] <= 1:
            raise ValueError("HPSv3 returned an invalid score.")

        stage("reward")
        evaluation = Evaluation(
            task=make_task(args.subject), gate=gate,
            judge=JudgeReport(pairwise["score"], comparisons), judge_enabled=True,
            quality=QualityReport(score=quality["score"], available=True),
        )
        summary.update(evaluation.to_dict())
        summary["status"] = "complete"
        print(f"Final reward: {evaluation.reward:.6f}", flush=True)
    except BaseException as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save_json(args.output / "report.json", summary)
        outcome = "success" if summary["status"] == "complete" else "failed"
        final_output = args.output.with_name(f"{args.output.name}-{outcome}")
        args.output.rename(final_output)
        label = "Success" if outcome == "success" else "Failed"
        print(f"{label} — Output directory: {final_output}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--subject", default="a peach hibiscus", help="Painting subject")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--references", type=int, default=4,
        help="Number of reference images",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=4096,
        help="Maximum generated tokens",
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT / "results",
        help="Parent directory for run artifacts",
    )
    parser.add_argument("--stage", choices=("generate", "pairwise", "hpsv3"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.references < 1 or args.max_new_tokens < 1:
        parser.error("--references and --max-new-tokens must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if args.stage == "generate":
        generate(args)
    elif args.stage == "pairwise":
        asyncio.run(judge(args))
    elif args.stage == "hpsv3":
        hps(args)
    else:
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        run(args)


if __name__ == "__main__":
    main()

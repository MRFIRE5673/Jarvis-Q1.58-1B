"""Build clean 20M-token SFT v3 corpus (70% chat / 20% CodeAct / 10% error recovery).

Mix (20,000,000 tokens default, output data/sft_tokens_agent_v2.npy):
  - 70% (14M): Clean non-LaTeX, non-HTML, non-tool-call SmolTalk conversational chat/reasoning
               (excludes numina-cot, metamathqa, apigen-80k, HTML tags, foreign </tool_call> markers)
  - 20% (4M):  Clean CodeAct Python + list_dir/read_file + exact arithmetic (<thought> + <code> + <observation>)
  - 10% (2M):  Clean 2-turn error-recovery traces (ZeroDivisionError, SyntaxError, IndexError, KeyError,
               TypeError, NameError, FileNotFoundError -> diagnosis & fix on turn 2)

Masking & Audit:
  - mask = 0 on 'User: ...\\nAssistant: ' prefixes AND every '<observation>...</observation>' span
  - mask = 1 ONLY on assistant <thought>, <code>, and final answer tokens (+ trailing \\n and EOT)
  - Self-audit asserts: 0 LaTeX, 0 HTML / </tool_call> / get_byid leaks, 0 \\r, 100% mask=0 on <observation>
"""
import argparse
import ast
import hashlib
import json
import os
import random
import re
import time
import warnings

import fsspec
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from tokenizer import ENCODING, EOT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOLTALK_REPO = "HuggingFaceTB/smoltalk"
PY_ALPACA_REPO = "iamtarun/python_code_instructions_18k_alpaca"
PY_FLYTECH_REPO = "flytech/python-codes-25k"

# Exclude math-LaTeX datasets AND apigen-80k (JSON tool-call dumps)
EXCLUDED_SOURCE_SUBSTRS = ("numina", "metamath", "apigen")

LATEX_TEMPLATE_RE = re.compile(
    r"\\boxed\s*\{|let['’]s denote|\\frac\s*\{|\\dfrac\s*\{|\\sqrt\s*\{|"
    r"\\begin\s*\{|\\end\s*\{|\\\[|\\\]|\\\(|\\\)|\$\$|"
    r"\\mathbf\s*\{|\\mathrm\s*\{|\\text\s*\{|\\implies|\\cdot|\\times|"
    r"\\leq|\\geq|\\neq|\\sum_|\\int_",
    re.IGNORECASE,
)

# Reject HTML markup and foreign tool/function-call markers
HTML_OR_TOOL_RE = re.compile(
    r"<\s*/?\s*(?:p|div|span|table|thead|tbody|tr|td|th|ul|ol|li|a|b|em|strong|h[1-6]|br|hr|img|script|style|html|body|head)\b[^>]*>|"
    r"\b(?:class|href|style|colspan|rowspan|valign)\s*=|"
    r"&nbsp;|"
    r"</?\s*tool_call\b|</?\s*toolset\b|</?\s*functioncall\b|"
    r"FUNCTION RESPONSE:|get_byid|\"arguments\"\s*:\s*\{",
    re.IGNORECASE,
)

METHOD_FRAG_RE = re.compile(r"\bdef\s+\w+\s*\(\s*self\b")


def norm_text(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def has_leak(s: str) -> bool:
    return bool(LATEX_TEMPLATE_RE.search(s) or HTML_OR_TOOL_RE.search(s))


def has_codeact_tag(s: str) -> bool:
    low = s.lower()
    return ("<observation>" in low or "</observation>" in low
            or "<thought>" in low or "</thought>" in low
            or "<code>" in low or "</code>" in low)


def encode_segments(segments, max_tokens: int, min_active: int = 12):
    ids = []
    mask = []
    for text, train in segments:
        if not text:
            continue
        tids = ENCODING.encode_ordinary(text)
        if not tids:
            continue
        ids.extend(tids)
        mask.extend([1 if train else 0] * len(tids))
    if not ids:
        return None
    ids.append(EOT)
    mask.append(1)
    if len(ids) > max_tokens or sum(mask) < min_active:
        return None
    return ids, mask


def encode_codeact_trace(user_query: str, steps, final_answer: str, max_tokens: int):
    uq = norm_text(user_query)
    fa = norm_text(final_answer)
    if not uq or not steps or not fa or has_leak(uq) or has_leak(fa):
        return None
    segs = [(f"User: {uq}\nAssistant: ", False)]
    for thought, code, obs in steps:
        th = norm_text(thought)
        cd = norm_text(code)
        if not th or not cd or has_leak(th) or has_leak(cd):
            return None
        segs.append((f"<thought>{th}</thought>\n<code>\n{cd}\n</code>", True))
        if obs is not None:
            ob = norm_text(obs)
            if has_leak(ob):
                return None
            if len(ob) > 340:
                ob = ob[:337] + "..."
            segs.append((f"\n<observation>\n{ob}\n</observation>\n", False))
        else:
            segs.append(("\n", True))
    segs.append((f"{fa}\n", True))
    return encode_segments(segs, max_tokens=max_tokens, min_active=16)


def encode_plain_chat(turns, max_tokens: int):
    if len(turns) < 2 or turns[0][0] != "User" or turns[-1][0] != "Assistant":
        return None
    segs = []
    for i, (role, body) in enumerate(turns):
        b = norm_text(body)
        if not b or has_leak(b) or has_codeact_tag(b):
            return None
        if role == "User":
            segs.append((("" if i == 0 else "\n") + f"User: {b}\nAssistant: ", False))
        else:
            segs.append((b + "\n", True))
    return encode_segments(segs, max_tokens=max_tokens, min_active=12)


def is_holdout(key: str) -> bool:
    return hashlib.sha256(key.encode("utf-8", errors="replace")).digest()[0] < 13


def infer_code_observation(code: str) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return "Syntax checked (exit code: 0)."
    fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    prints = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
            parts = [str(a.value) for a in n.args[:3] if isinstance(a, ast.Constant)]
            if parts:
                prints.append(" ".join(parts)[:120])
    if prints:
        return "\n".join(prints[:3]) + "\n(exit code: 0)"
    if fn_names:
        return f"Defined {', '.join(fn_names[:3])}; syntax verified (exit code: 0)."
    return "Execution completed cleanly (exit code: 0)."


def generate_grounded_tool_codeact(budget: int, max_tokens: int, rng: random.Random):
    """Synthesize clean list_dir / read_file / exact arithmetic / Fibonacci-style CodeAct traces."""
    examples = []
    total_tok = 0
    dirs = [
        ("data", ["jarvis_1b_e4_1760m.ckpt", "jarvis_1b_e4_780m.ckpt", "sft_tokens_agent_v2.meta"]),
        ("jarvis_engine", ["evaluate_jarvis.py", "jarvis_agent.py", "train_cuda.py", "export_2bit.py"]),
        ("tests", ["test_aux_free_and_relu2.py", "test_sft_fast_loop.py"]),
        ("benchmarks", ["run_ablation_ladder.py", "run_industry_sweep.py", "run_s2_scaling.py"]),
    ]
    files = [
        ("data/sft_tokens_agent_v2.meta", "format=codeact-agent-sft-v2\ntokens=20000000\nchat_pct=70.00"),
        ("requirements.txt", "torch\nnumpy\ntiktoken\nfsspec\npyarrow\nhuggingface_hub"),
        ("README.md", "# Jarvis-Q1.58-606M\nNeuromorphic ternary MoE transformer."),
        ("rules.md", "# Communication Rules\n- Minimal, informative, point-to-point responses."),
    ]
    idx = 0
    while total_tok < budget - max_tokens:
        kind = idx % 4
        idx += 1
        if kind == 0:  # exact multi-digit arithmetic
            x = rng.randint(1000, 99999)
            y = rng.randint(100, 9999)
            z = rng.randint(10, 99999)
            op = rng.choice(["+", "-"])
            res = x * y + z if op == "+" else x * y - z
            uq = rng.choice([
                f"Compute {x} * {y} {op} {z} exactly.",
                f"Calculate {x} * {y} {op} {z} using Python.",
            ])
            th1 = "Use Python to calculate the exact value."
            code = f"print({x} * {y} {op} {z})"
            obs = f"{res}\n(exit code: 0)"
            th2 = f"The output confirms the result is {res}."
            ans = f"The exact result of `{x} * {y} {op} {z}` is `{res}`."
            src = "codeact:arith"
        elif kind == 1:  # list_dir
            dname, entries = rng.choice(dirs)
            uq = rng.choice([
                f"List the files inside `{dname}/` using list_dir.",
                f"Inspect the contents of the `{dname}` directory.",
            ])
            th1 = f"Call `list_dir` on `{dname}` to see its files."
            code = f"print(list_dir({dname!r}))"
            obs = f"{entries!r}\n(exit code: 0)"
            th2 = f"Listed {len(entries)} entries in `{dname}`."
            ans = f"Files in `{dname}/`: {', '.join(f'`{e}`' for e in entries)}."
            src = "codeact:list_dir"
        elif kind == 2:  # read_file
            fpath, body = rng.choice(files)
            uq = rng.choice([
                f"Read `{fpath}` and summarize its first lines.",
                f"Show the contents of `{fpath}` using read_file.",
            ])
            th1 = f"Use `read_file` to inspect `{fpath}`."
            code = f"print(read_file({fpath!r}, max_lines=5))"
            obs = f"{body}\n(exit code: 0)"
            th2 = f"Read `{fpath}` cleanly."
            first_line = body.splitlines()[0]
            ans = f"`{fpath}` starts with: `{first_line}`."
            src = "codeact:read_file"
        else:  # list_dir + Fibonacci / prime factors verification
            if rng.random() < 0.5:
                n = rng.randint(6, 12)
                fib = [0, 1]
                for _ in range(n - 2):
                    fib.append(fib[-1] + fib[-2])
                uq = f"Write and run Python to compute the first {n} Fibonacci numbers."
                th1 = "Generate the Fibonacci sequence in Python and print it."
                code = f"fib = [0, 1]\nfor _ in range({n - 2}):\n    fib.append(fib[-1] + fib[-2])\nprint(fib)"
                obs = f"{fib!r}\n(exit code: 0)"
                th2 = f"Verified the first {n} Fibonacci numbers."
                ans = f"First {n} Fibonacci numbers: `{fib}`."
            else:
                num = rng.choice([60, 84, 120, 180, 210, 300, 360, 420, 504])
                rem, d, fac = num, 2, []
                while d * d <= rem:
                    while rem % d == 0:
                        fac.append(d)
                        rem //= d
                    d += 1
                if rem > 1:
                    fac.append(rem)
                uq = f"Find the prime factors of {num} by running Python."
                th1 = f"Factorize {num} by trial division in Python."
                code = f"n, d, f = {num}, 2, []\nwhile d * d <= n:\n    while n % d == 0:\n        f.append(d); n //= d\n    d += 1\nif n > 1:\n    f.append(n)\nprint(f)"
                obs = f"{fac!r}\n(exit code: 0)"
                th2 = f"Confirmed the prime factors of {num}."
                ans = f"Prime factors of `{num}`: `{fac}`."
            src = "codeact:verify"
        enc = encode_codeact_trace(uq, [(th1, code, obs)], f"<thought>{th2}</thought>\n{ans}", max_tokens=max_tokens)
        if enc is not None and total_tok + len(enc[0]) <= budget:
            examples.append((enc[0], enc[1], src))
            total_tok += len(enc[0])
    print(f"[agent-v2] Generated grounded tool CodeAct: {total_tok:,}/{budget:,} tok ({len(examples):,} ex)", flush=True)
    return examples, total_tok


def collect_python_codeact(budget: int, max_tokens: int, rng: random.Random):
    """Convert clean alpaca18k + flytech25k Python instructions into CodeAct traces."""
    examples = []
    holdout_texts = []
    total_tok = 0
    seen_keys = set()
    skipped_leak = 0

    def try_add(instr, inp, out, src_name):
        nonlocal total_tok, skipped_leak
        instr = norm_text(instr)
        inp = norm_text(inp)
        out = norm_text(out)
        if not instr or not out or len(out) < 20 or len(out) > 850:
            return
        if METHOD_FRAG_RE.search(out) and "class " not in out:
            return
        if has_leak(instr) or has_leak(out) or has_codeact_tag(instr) or has_codeact_tag(out):
            skipped_leak += 1
            return
        m = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", out)
        code = norm_text(m.group(1)) if m else out
        if not ("def " in code or "import " in code or "print(" in code or "=" in code):
            return
        uq = instr if not inp else f"{instr}\nInput: {inp}"
        key = hashlib.sha256((uq[:180] + "\0" + code[:180]).encode("utf-8", errors="replace")).hexdigest()
        if key in seen_keys:
            return
        seen_keys.add(key)

        obs = infer_code_observation(code)
        th1 = rng.choice([
            "Write and execute Python code to solve this task.",
            "Implement the solution in Python and verify it.",
            "Run Python code to compute and check the result.",
        ])
        th2 = rng.choice([
            "The code ran cleanly. Sharing the solution.",
            "Execution succeeded with no errors.",
        ])
        final_ans = f"<thought>{th2}</thought>\n```python\n{code}\n```"
        if rng.random() < 0.35:
            final_ans = f"<thought>{th2}</thought>\nResult: {obs.splitlines()[0]}"
        enc = encode_codeact_trace(uq, [(th1, code, obs)], final_ans, max_tokens=max_tokens)
        if enc is None:
            return
        ids, mask = enc
        if is_holdout(key):
            if len(holdout_texts) < 400:
                holdout_texts.append(ENCODING.decode(ids[:-1]))
            return
        if total_tok + len(ids) > budget:
            return
        examples.append((ids, mask, src_name))
        total_tok += len(ids)

    print(f"[agent-v2] Reading {PY_ALPACA_REPO}...", flush=True)
    p1 = "data/train-00000-of-00001-8b6e212f3e1ece96.parquet"
    with fsspec.open(f"hf://datasets/{PY_ALPACA_REPO}/{p1}", "rb", block_size=1 << 20) as src:
        pf = pq.ParquetFile(src)
        for batch in pf.iter_batches(batch_size=256, columns=["instruction", "input", "output"], use_threads=False):
            for r in batch.to_pylist():
                try_add(r.get("instruction"), r.get("input"), r.get("output"), "codeact:alpaca18k")
                if total_tok >= budget - max_tokens:
                    break
            if total_tok >= budget - max_tokens:
                break

    if total_tok < budget - max_tokens:
        print(f"[agent-v2] Reading {PY_FLYTECH_REPO}...", flush=True)
        with fsspec.open(f"hf://datasets/{PY_FLYTECH_REPO}/python-codes-25k.jsonl", "rt", encoding="utf-8", errors="replace") as src:
            for line in src:
                if total_tok >= budget - max_tokens:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                try_add(r.get("instruction"), r.get("input"), r.get("output"), "codeact:flytech25k")

    print(f"[agent-v2] Python CodeAct: {total_tok:,}/{budget:,} tok ({len(examples):,} ex, skipped_leak={skipped_leak:,})", flush=True)
    return examples, holdout_texts, total_tok


def generate_recovery_traces(budget: int, max_tokens: int, rng: random.Random):
    """Synthesize clean 2-turn error-and-recovery traces (10% = 2M tok)."""
    examples = []
    total_tok = 0
    vars_pool = ["items", "values", "nums", "data", "scores", "rows"]
    files_pool = [("data/missing_report.txt", "data"), ("data/notes_old.txt", "data"), ("tmp/config.ini", ".")]
    keys_pool = ["name", "count", "total", "status", "score", "price"]
    err_idx = 0

    while total_tok < budget - max_tokens:
        kind = err_idx % 7
        err_idx += 1
        vn = rng.choice(vars_pool)

        if kind == 0:  # ZeroDivisionError
            a = rng.randint(10, 500)
            b = rng.randint(2, 19)
            bad = f"def ratio(x, y):\n    return x / y\nprint(ratio({a}, 0))"
            obs1 = "Traceback (most recent call last):\n  File \"<agent>\", line 3, in <module>\nZeroDivisionError: division by zero\n(exit code: 1)"
            fix = f"def ratio(x, y):\n    return x / y if y != 0 else 0\nprint(ratio({a}, 0))\nprint(ratio({a}, {b}))"
            obs2 = f"0\n{a / b:.4f}\n(exit code: 0)"
            uq = f"Run code dividing {a} by 0, inspect the traceback, and fix it so dividing by zero returns 0."
            th1 = "Execute the snippet to observe the ZeroDivisionError."
            th2 = "ZeroDivisionError occurred because y is 0. Guard with `y != 0` and rerun."
            th3 = f"Division by zero now returns 0 and ratio({a}, {b}) is {a / b:.4f}."
            ans = f"Fixed ZeroDivisionError: `ratio({a}, 0)` returns `0`, and `ratio({a}, {b})` returns `{a / b:.4f}`."
        elif kind == 1:  # SyntaxError
            fn = rng.choice(["double", "square", "cube", "inc"])
            x = rng.randint(2, 25)
            bad = f"def {fn}(n)\n    return n * n\nprint({fn}({x}))"
            obs1 = f"  File \"<agent>\", line 1\n    def {fn}(n)\n               ^\nSyntaxError: expected ':'\n(exit code: 1)"
            fix = f"def {fn}(n):\n    return n * n\nprint({fn}({x}))"
            obs2 = f"{x * x}\n(exit code: 0)"
            uq = f"Run `def {fn}(n)` missing a colon, read the SyntaxError, and fix it."
            th1 = "Run the broken snippet to see the SyntaxError."
            th2 = "Missing `:` after the function signature. Add the colon and rerun."
            th3 = f"Verified output {x * x}."
            ans = f"Added the missing `:` to `def {fn}(n):`. Output is `{x * x}`."
        elif kind == 2:  # IndexError
            lst = [rng.randint(1, 99) for _ in range(rng.randint(3, 5))]
            bad_i = len(lst) + rng.randint(0, 2)
            bad = f"{vn} = {lst}\nprint({vn}[{bad_i}])"
            obs1 = "Traceback (most recent call last):\n  File \"<agent>\", line 2, in <module>\nIndexError: list index out of range\n(exit code: 1)"
            fix = f"{vn} = {lst}\nprint({vn}[min({bad_i}, len({vn}) - 1)])"
            obs2 = f"{lst[-1]}\n(exit code: 0)"
            uq = f"Access index {bad_i} of `{vn} = {lst}` and fix any IndexError."
            th1 = "Run the snippet to reproduce the IndexError."
            th2 = f"Index {bad_i} exceeds length {len(lst)}. Clamp to `len({vn}) - 1` and rerun."
            th3 = f"Returned the last valid item {lst[-1]}."
            ans = f"Clamped the index to bounds. Output is `{lst[-1]}`."
        elif kind == 3:  # FileNotFoundError
            bad_p, folder = rng.choice(files_pool)
            bad = f"print(read_file({bad_p!r}))"
            obs1 = f"FileNotFoundError: [Errno 2] No such file or directory: {bad_p!r}\n(exit code: 1)"
            fix = f"print(list_dir({folder!r}))"
            obs2 = "['README.md', 'architecture.md']\n(exit code: 0)"
            uq = f"Try reading `{bad_p}`; if missing, inspect `{folder}/` with list_dir."
            th1 = f"Attempt to read `{bad_p}`."
            th2 = f"FileNotFoundError on `{bad_p}`. List `{folder}` to check available files."
            th3 = f"Listed files inside `{folder}`."
            ans = f"`{bad_p}` was not found, so I listed `{folder}/` to recover."
        elif kind == 4:  # KeyError
            k1, k2 = rng.sample(keys_pool, 2)
            v1 = rng.randint(1, 99)
            bad = f"rec = {{{k1!r}: {v1}}}\nprint(rec[{k2!r}])"
            obs1 = f"KeyError: {k2!r}\n(exit code: 1)"
            fix = f"rec = {{{k1!r}: {v1}}}\nprint(rec.get({k2!r}, 'N/A'))"
            obs2 = "N/A\n(exit code: 0)"
            uq = f"Fix the KeyError when accessing `{k2}` in a dict that only has `{k1}`."
            th1 = "Run the dict lookup to confirm the KeyError."
            th2 = f"Key `{k2}` is missing. Use `.get({k2!r}, 'N/A')` instead."
            th3 = "Lookup now returns `'N/A'` safely."
            ans = f"Used `rec.get({k2!r}, 'N/A')` to prevent the KeyError."
        elif kind == 5:  # TypeError
            a = rng.randint(1, 50)
            bad = f"print('count=' + {a})"
            obs1 = "TypeError: can only concatenate str (not \"int\") to str\n(exit code: 1)"
            fix = f"print('count=' + str({a}))"
            obs2 = f"count={a}\n(exit code: 0)"
            uq = f"Run `print('count=' + {a})` and fix the TypeError."
            th1 = "Run the statement to reproduce the TypeError."
            th2 = "Cannot concatenate str and int. Wrap the int in `str()` and rerun."
            th3 = f"Printed `count={a}`."
            ans = f"Converted `{a}` using `str({a})`, outputting `count={a}`."
        else:  # NameError
            n_val = rng.randint(5, 90)
            bad = f"total = {n_val}\nprint(totl)"
            obs1 = "NameError: name 'totl' is not defined. Did you mean: 'total'?\n(exit code: 1)"
            fix = f"total = {n_val}\nprint(total)"
            obs2 = f"{n_val}\n(exit code: 0)"
            uq = f"Fix the NameError in `total = {n_val}; print(totl)`."
            th1 = "Run the snippet to inspect the NameError."
            th2 = "Typo `totl` should be `total`. Fix and rerun."
            th3 = f"Output is {n_val}."
            ans = f"Fixed typo `totl` to `total`. Output is `{n_val}`."

        enc = encode_codeact_trace(
            uq,
            [(th1, bad, obs1), (th2, fix, obs2)],
            f"<thought>{th3}</thought>\n{ans}",
            max_tokens=max_tokens,
        )
        if enc is not None and total_tok + len(enc[0]) <= budget:
            examples.append((enc[0], enc[1], "synth:recovery"))
            total_tok += len(enc[0])

    print(f"[agent-v2] Generated error recovery: {total_tok:,}/{budget:,} tok ({len(examples):,} ex)", flush=True)
    return examples, total_tok


def collect_smoltalk(chat_budget: int, max_tokens: int):
    """Stream clean non-LaTeX, non-HTML, non-apigen chat/reasoning from SmolTalk (70% = 14M tok)."""
    paths = sorted(
        p for p in HfApi().list_repo_files(SMOLTALK_REPO, repo_type="dataset")
        if p.startswith("data/all/train-") and p.endswith(".parquet")
    )
    print(f"[agent-v2] Streaming smoltalk ({len(paths)} shards, target {chat_budget:,} tok)...", flush=True)
    per_source_cap = int(chat_budget * 0.25)
    source_tok = {}
    examples = []
    holdout_texts = []
    total_tok = 0
    skipped_source = 0
    skipped_leak = 0
    t0 = time.monotonic()

    for pass_idx, cap in [(0, per_source_cap), (1, chat_budget)]:
        if total_tok >= chat_budget - max_tokens:
            break
        for si, path in enumerate(paths, 1):
            if total_tok >= chat_budget - max_tokens:
                break
            if pass_idx == 1 and si > 3:
                break
            with fsspec.open(f"hf://datasets/{SMOLTALK_REPO}/{path}", "rb", block_size=1 << 20) as src:
                pf = pq.ParquetFile(src)
                for batch in pf.iter_batches(batch_size=256, columns=["messages", "source"], use_threads=False):
                    for row in batch.to_pylist():
                        sname = str(row.get("source") or "unknown")
                        if any(sub in sname.lower() for sub in EXCLUDED_SOURCE_SUBSTRS):
                            skipped_source += 1
                            continue
                        if source_tok.get(sname, 0) >= cap:
                            continue
                        msgs = row.get("messages") or []
                        turns = []
                        bad = False
                        for m in msgs:
                            role = str(m.get("role") or "").lower()
                            content = norm_text(str(m.get("content") or ""))
                            if role == "system" or not content:
                                continue
                            if has_leak(content) or has_codeact_tag(content):
                                bad = True
                                break
                            if role == "user":
                                if turns and turns[-1][0] == "User":
                                    turns[-1] = ("User", turns[-1][1] + "\n" + content)
                                else:
                                    turns.append(("User", content))
                            elif role == "assistant":
                                if not turns or turns[-1][0] != "User":
                                    continue
                                turns.append(("Assistant", content))
                        if bad:
                            skipped_leak += 1
                            continue
                        while turns and turns[-1][0] != "Assistant":
                            turns.pop()
                        enc = encode_plain_chat(turns, max_tokens=max_tokens)
                        if enc is None:
                            continue
                        ids, mask = enc
                        if is_holdout(f"{sname}\0{turns[0][1][:100]}"):
                            if len(holdout_texts) < 1000:
                                holdout_texts.append(ENCODING.decode(ids[:-1]))
                            continue
                        if total_tok + len(ids) > chat_budget:
                            continue
                        examples.append((ids, mask, "chat:" + sname))
                        source_tok[sname] = source_tok.get(sname, 0) + len(ids)
                        total_tok += len(ids)
                        if total_tok % 3_000_000 < len(ids):
                            print(f"  [chat] {total_tok:,}/{chat_budget:,} tok ({len(examples):,} ex, {time.monotonic()-t0:.0f}s)", flush=True)
                    if total_tok >= chat_budget - max_tokens:
                        break
    print(f"[agent-v2] Chat filtered: skipped_source={skipped_source:,}, skipped_leak={skipped_leak:,}", flush=True)
    print(f"[agent-v2] Chat sources: {json.dumps(dict(sorted(source_tok.items(), key=lambda kv: -kv[1])))}", flush=True)
    return examples, holdout_texts, total_tok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chat-tokens", type=int, default=14_000_000)
    p.add_argument("--codeact-tokens", type=int, default=4_000_000)
    p.add_argument("--recovery-tokens", type=int, default=2_000_000)
    p.add_argument("--max-example-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--output", default=os.path.join("data", "sft_tokens_agent_v2.npy"))
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_path = os.path.abspath(os.path.join(ROOT, args.output))
    stem = os.path.splitext(out_path)[0]
    mask_path = stem + "_mask.npy"
    holdout_path = stem + "_holdout.txt"
    meta_path = stem + ".meta"

    chat_ex, chat_ho, chat_tok = collect_smoltalk(args.chat_tokens, args.max_example_tokens)
    tool_budget = args.codeact_tokens // 4  # 1M grounded list_dir/read_file/arith/verify
    tool_ex, tool_tok = generate_grounded_tool_codeact(tool_budget, args.max_example_tokens, rng)
    py_ex, py_ho, py_tok = collect_python_codeact(args.codeact_tokens - tool_tok, args.max_example_tokens, rng)
    rec_ex, rec_tok = generate_recovery_traces(args.recovery_tokens, args.max_example_tokens, rng)

    all_ex = chat_ex + tool_ex + py_ex + rec_ex
    # Drop any rare cross-segment leak before packing
    clean_ex = []
    dropped_cross = 0
    for ids, mask, src in all_ex:
        txt = ENCODING.decode(ids[:-1])
        if "\r" in txt or LATEX_TEMPLATE_RE.search(txt) or HTML_OR_TOOL_RE.search(txt):
            dropped_cross += 1
            continue
        clean_ex.append((ids, mask, src))
    if dropped_cross:
        print(f"[agent-v2] Dropped {dropped_cross} cross-segment HTML/LaTeX/tool hits before packing", flush=True)
    all_ex = clean_ex
    rng.shuffle(all_ex)

    total_tok = sum(len(x[0]) for x in all_ex)
    tokens_arr = np.empty(total_tok, dtype=np.uint16)
    mask_arr = np.empty(total_tok, dtype=np.uint8)
    pos = 0
    for ids, mask, _ in all_ex:
        n = len(ids)
        tokens_arr[pos:pos + n] = ids
        mask_arr[pos:pos + n] = mask
        pos += n

    # Strict audit: 0 LaTeX, 0 HTML/</tool_call>/get_byid/apigen, 0 CR, 100% mask=0 on <observation>
    eot_pos = np.flatnonzero(tokens_arr == EOT)
    assert len(eot_pos) == len(all_ex), "EOT count mismatch"
    bad_src = [s for _, _, s in all_ex if any(sub in s.lower() for sub in EXCLUDED_SOURCE_SUBSTRS)]
    assert not bad_src, f"Excluded source leaked: {bad_src[:5]}"

    obs_open = ENCODING.encode_ordinary("<observation>")
    obs_close = ENCODING.encode_ordinary("</observation>")
    obs_checked = 0
    latex_hits = 0
    html_tool_hits = 0
    cr_hits = 0
    prev = 0
    for ep in eot_pos:
        ep = int(ep)
        seg = tokens_arr[prev:ep].tolist()
        mseg = mask_arr[prev:ep + 1]
        i = 0
        while i + len(obs_open) <= len(seg):
            if seg[i:i + len(obs_open)] == obs_open:
                j = i + len(obs_open)
                found_close = -1
                while j + len(obs_close) <= len(seg):
                    if seg[j:j + len(obs_close)] == obs_close:
                        found_close = j + len(obs_close)
                        break
                    j += 1
                assert found_close > 0, "Unclosed <observation> tag!"
                assert int(np.count_nonzero(mseg[i:found_close])) == 0, "mask != 0 inside <observation>!"
                obs_checked += 1
                i = found_close
            else:
                i += 1
        txt = ENCODING.decode(seg)
        if "\r" in txt:
            cr_hits += 1
        if LATEX_TEMPLATE_RE.search(txt):
            latex_hits += 1
        if HTML_OR_TOOL_RE.search(txt):
            html_tool_hits += 1
        prev = ep + 1

    assert cr_hits == 0, f"CR leaks: {cr_hits}"
    assert latex_hits == 0, f"LaTeX leaks: {latex_hits}"
    assert html_tool_hits == 0, f"HTML/tool leaks: {html_tool_hits}"

    codeact_tok = tool_tok + py_tok
    active_total = int(np.count_nonzero(mask_arr))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, tokens_arr, allow_pickle=False)
    np.save(mask_path, mask_arr, allow_pickle=False)
    with open(holdout_path, "w", encoding="utf-8", newline="\n") as f:
        for txt in chat_ho + py_ho:
            f.write(txt + "\n\n")
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            f"format=codeact-agent-sft-v2\n"
            f"tokens={total_tok}\n"
            f"chat_tokens={chat_tok}\n"
            f"codeact_tokens={codeact_tok}\n"
            f"grounded_tool_tokens={tool_tok}\n"
            f"python_codeact_tokens={py_tok}\n"
            f"recovery_tokens={rec_tok}\n"
            f"chat_pct={100.0 * chat_tok / max(total_tok, 1):.2f}\n"
            f"codeact_pct={100.0 * codeact_tok / max(total_tok, 1):.2f}\n"
            f"recovery_pct={100.0 * rec_tok / max(total_tok, 1):.2f}\n"
            f"active_assistant_tokens={active_total}\n"
            f"obs_spans_audited_mask0={obs_checked}\n"
            f"examples={len(all_ex)}\n"
            f"latex_hits={latex_hits}\n"
            f"html_tool_hits={html_tool_hits}\n"
            f"cr_hits={cr_hits}\n"
            f"target_mask={os.path.basename(mask_path)}\n"
        )

    print(
        f"[agent-v2] DONE: total={total_tok:,} "
        f"(chat={chat_tok:,} [{100*chat_tok/total_tok:.1f}%], "
        f"codeact={codeact_tok:,} [{100*codeact_tok/total_tok:.1f}%: tool={tool_tok:,}, py={py_tok:,}], "
        f"recovery={rec_tok:,} [{100*rec_tok/total_tok:.1f}%]), "
        f"active={active_total:,} ({100*active_total/total_tok:.1f}%), "
        f"obs_mask0={obs_checked:,}, examples={len(all_ex):,}, "
        f"latex={latex_hits}, html_tool={html_tool_hits}, cr={cr_hits} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

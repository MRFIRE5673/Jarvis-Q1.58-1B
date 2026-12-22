"""Build a clean chat-dominant SFT corpus (80% multi-turn chat/reasoning, 20% standalone Python).

Template matches evaluate_jarvis.py and jarvis_agent.py 1-to-1:
  User: <prompt>\nAssistant: <response>\n<|endoftext|>
  (Multi-turn: User: ...\nAssistant: ...\nUser: ...\nAssistant: ...\n<|endoftext|>)
"""
import argparse
import hashlib
import json
import os
import random
import re
import time

import fsspec
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from tokenizer import ENCODING, EOT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOLTALK_REPO = "HuggingFaceTB/smoltalk"
PY_ALPACA_REPO = "iamtarun/python_code_instructions_18k_alpaca"
PY_FLYTECH_REPO = "flytech/python-codes-25k"
METHOD_FRAG_RE = re.compile(r"\bdef\s+\w+\s*\(\s*self\b")
EXCLUDED_SOURCE_SUBSTRS = ("numina", "metamath")
LATEX_TEMPLATE_RE = re.compile(
    r"\\boxed\s*\{|let['’]s denote|\\frac\s*\{|\\dfrac\s*\{|\\sqrt\s*\{|"
    r"\\begin\s*\{|\\end\s*\{|\\\[|\\\]|\\\(|\\\)|\$\$|"
    r"\\mathbf\s*\{|\\mathrm\s*\{|\\text\s*\{|\\implies|\\cdot|\\times|"
    r"\\leq|\\geq|\\neq|\\sum_|\\int_",
    re.IGNORECASE,
)
ASSISTANT_MARKER = ENCODING.encode_ordinary("\nAssistant: ")  # [198, 48902, 25, 220]


def has_latex_template(text: str) -> bool:
    return bool(LATEX_TEMPLATE_RE.search(text))


def norm_text(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def encode_conversation(turns, max_tokens: int, min_resp_tokens: int = 8):
    """Encode list of ('User'|'Assistant', text) turns -> (ids, mask) or None.

    Prompt prefix tokens (incl. 'User: ...\\nAssistant: ') get mask=0.
    Every Assistant reply token (incl. '\\n' and final EOT) gets mask=1.
    """
    if len(turns) < 2 or turns[0][0] != "User" or turns[-1][0] != "Assistant":
        return None
    ids = []
    mask = []
    has_resp = False
    for i, (role, body) in enumerate(turns):
        body = norm_text(body)
        if not body:
            return None
        if role == "User":
            prefix = ("" if i == 0 else "\n") + f"User: {body}\nAssistant: "
            pids = ENCODING.encode_ordinary(prefix)
            ids.extend(pids)
            mask.extend([0] * len(pids))
        else:
            rids = ENCODING.encode_ordinary(body + "\n")
            if len(rids) < min_resp_tokens:
                return None
            ids.extend(rids)
            mask.extend([1] * len(rids))
            has_resp = True
            # Verify prompt immediately before this reply ends with "\nAssistant: "
            if i == 1 and ids[len(ids) - len(rids) - len(ASSISTANT_MARKER):len(ids) - len(rids)] != ASSISTANT_MARKER:
                return None
    if not has_resp:
        return None
    ids.append(EOT)
    mask.append(1)
    if len(ids) > max_tokens:
        return None
    return ids, mask


def is_holdout(key: str) -> bool:
    return hashlib.sha256(key.encode("utf-8", errors="replace")).digest()[0] < 13  # ~5%


def collect_smoltalk(chat_budget: int, max_tokens: int, latex_free: bool = False):
    """Stream across all smoltalk train shards with per-source cap for balanced diversity."""
    paths = sorted(
        p for p in HfApi().list_repo_files(SMOLTALK_REPO, repo_type="dataset")
        if p.startswith("data/all/train-") and p.endswith(".parquet")
    )
    print(f"[sft-chat] Found {len(paths)} smoltalk train shards (latex_free={latex_free})", flush=True)
    # Cap any single sub-source to 22% of chat budget so math/rewrite/etc. stay balanced
    per_source_cap = int(chat_budget * 0.22)
    source_tok = {}
    examples = []
    holdout_texts = []
    total_tok = 0
    seen = 0
    skipped_source = 0
    skipped_latex = 0
    t0 = time.monotonic()

    # Pass 1: read shards with balanced per-source cap; skip system messages cleanly
    for pass_idx, cap in [(0, per_source_cap), (1, chat_budget)]:
        if total_tok >= chat_budget:
            break
        for si, path in enumerate(paths, 1):
            if total_tok >= chat_budget:
                break
            if pass_idx == 1 and si > 2:
                break
            print(f"[sft-chat] Reading smoltalk pass={pass_idx} shard {si}/{len(paths)}: {path}", flush=True)
            with fsspec.open(f"hf://datasets/{SMOLTALK_REPO}/{path}", "rb", block_size=1 << 20) as src:
                pf = pq.ParquetFile(src)
                for batch in pf.iter_batches(batch_size=256, columns=["messages", "source"], use_threads=False):
                    for row in batch.to_pylist():
                        seen += 1
                        sname = str(row.get("source") or "unknown")
                        if latex_free and any(sub in sname.lower() for sub in EXCLUDED_SOURCE_SUBSTRS):
                            skipped_source += 1
                            continue
                        if source_tok.get(sname, 0) >= cap:
                            continue
                        msgs = row.get("messages") or []
                        turns = []
                        latex_hit = False
                        for m in msgs:
                            role = str(m.get("role") or "").lower()
                            content = norm_text(str(m.get("content") or ""))
                            if role == "system" or not content:
                                continue
                            if latex_free and has_latex_template(content):
                                latex_hit = True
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
                        if latex_hit:
                            skipped_latex += 1
                            continue
                        # Trim trailing user turn if present
                        while turns and turns[-1][0] != "Assistant":
                            turns.pop()
                        if len(turns) < 2:
                            continue
                        # Avoid empty boilerplate or degenerate single-word replies
                        enc = encode_conversation(turns, max_tokens=max_tokens, min_resp_tokens=12)
                        if enc is None:
                            continue
                        ids, mask = enc
                        # Filter any residual \r or malformed markers
                        if is_holdout(f"{sname}\0{turns[0][1][:120]}\0{turns[-1][1][:120]}"):
                            if len(holdout_texts) < 4000:
                                holdout_texts.append(ENCODING.decode(ids[:-1]))
                            continue
                        if total_tok + len(ids) > chat_budget:
                            if total_tok >= chat_budget - max_tokens:
                                break
                            continue
                        examples.append((ids, mask, "chat:" + sname))
                        source_tok[sname] = source_tok.get(sname, 0) + len(ids)
                        total_tok += len(ids)
                        if seen % 20000 == 0 or total_tok % 2_000_000 < len(ids):
                            print(
                                f"  [chat] {total_tok:,}/{chat_budget:,} tok  "
                                f"examples={len(examples):,}  sources={len(source_tok)}  {time.monotonic()-t0:.0f}s",
                                flush=True,
                            )
                    if total_tok >= chat_budget - max_tokens:
                        break
        if total_tok >= chat_budget - max_tokens:
            break

    print(f"[sft-chat] Filtered: skipped_source={skipped_source:,}, skipped_latex={skipped_latex:,}", flush=True)
    print("[sft-chat] Chat source breakdown:", json.dumps(dict(sorted(source_tok.items(), key=lambda kv: -kv[1]))), flush=True)
    return examples, holdout_texts, total_tok


def collect_python(code_budget: int, max_tokens: int, latex_free: bool = False):
    """Collect clean standalone Python coding instructions (exclude class-method fragments)."""
    examples = []
    holdout_texts = []
    total_tok = 0
    seen_keys = set()

    def try_add(instr, inp, out, src_name):
        nonlocal total_tok
        instr = norm_text(instr or "")
        inp = norm_text(inp or "")
        out = norm_text(out or "")
        if not instr or not out or len(out) < 24:
            return
        if latex_free and (has_latex_template(instr) or has_latex_template(inp) or has_latex_template(out)):
            return
        if METHOD_FRAG_RE.search(out) and "class " not in out:
            return
        if "def " not in out and "import " not in out and "print(" not in out and "=" not in out:
            return
        user_msg = instr if not inp else f"{instr}\nInput: {inp}"
        key = hashlib.sha256((user_msg[:200] + "\0" + out[:200]).encode("utf-8", errors="replace")).hexdigest()
        if key in seen_keys:
            return
        seen_keys.add(key)
        # Wrap code cleanly in a markdown python block if not already fenced
        resp = out if "```" in out else f"```python\n{out}\n```"
        enc = encode_conversation([("User", user_msg), ("Assistant", resp)], max_tokens=max_tokens, min_resp_tokens=12)
        if enc is None:
            return
        ids, mask = enc
        if is_holdout(key):
            if len(holdout_texts) < 1000:
                holdout_texts.append(ENCODING.decode(ids[:-1]))
            return
        if total_tok + len(ids) > code_budget:
            return
        examples.append((ids, mask, src_name))
        total_tok += len(ids)

    # Primary: iamtarun/python_code_instructions_18k_alpaca
    print(f"[sft-chat] Reading {PY_ALPACA_REPO}...", flush=True)
    p1 = "data/train-00000-of-00001-8b6e212f3e1ece96.parquet"
    with fsspec.open(f"hf://datasets/{PY_ALPACA_REPO}/{p1}", "rb", block_size=1 << 20) as src:
        pf = pq.ParquetFile(src)
        for batch in pf.iter_batches(batch_size=256, columns=["instruction", "input", "output"], use_threads=False):
            for r in batch.to_pylist():
                try_add(r.get("instruction"), r.get("input"), r.get("output"), "py:alpaca18k")
                if total_tok >= code_budget - max_tokens:
                    break
            if total_tok >= code_budget - max_tokens:
                break
    print(f"  [code] After alpaca18k: {total_tok:,}/{code_budget:,} tok ({len(examples):,} ex)", flush=True)

    # Supplement if needed: flytech/python-codes-25k
    if total_tok < code_budget - max_tokens:
        print(f"[sft-chat] Supplementing from {PY_FLYTECH_REPO}...", flush=True)
        with fsspec.open(f"hf://datasets/{PY_FLYTECH_REPO}/python-codes-25k.jsonl", "rt", encoding="utf-8", errors="replace") as src:
            for line in src:
                if total_tok >= code_budget - max_tokens:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                try_add(r.get("instruction"), r.get("input"), r.get("output"), "py:flytech25k")
        print(f"  [code] After flytech25k: {total_tok:,}/{code_budget:,} tok ({len(examples):,} ex)", flush=True)

    return examples, holdout_texts, total_tok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chat-tokens", type=int, default=16_000_000)
    p.add_argument("--code-tokens", type=int, default=4_000_000)
    p.add_argument("--max-example-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latex-free", action="store_true",
                   help="exclude numina-cot/metamathqa sources and rows containing LaTeX math templates")
    p.add_argument("--output", default=os.path.join("data", "sft_tokens_chat.npy"))
    args = p.parse_args()

    out_path = os.path.abspath(os.path.join(ROOT, args.output))
    stem = os.path.splitext(out_path)[0]
    mask_path = stem + "_mask.npy"
    holdout_path = stem + "_holdout.txt"
    meta_path = stem + ".meta"

    chat_ex, chat_ho, chat_tok = collect_smoltalk(args.chat_tokens, args.max_example_tokens, latex_free=args.latex_free)
    code_ex, code_ho, code_tok = collect_python(args.code_tokens, args.max_example_tokens, latex_free=args.latex_free)

    all_ex = chat_ex + code_ex
    rng = random.Random(args.seed)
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

    # Self-audit: verify template, EOS placement, zero \r, no empty responses
    eot_pos = np.flatnonzero(tokens_arr == EOT)
    assert len(eot_pos) == len(all_ex), "EOT count mismatch"
    cr_count = 0
    min_active = 10**9
    prev = 0
    for ep in eot_pos[:500]:
        ep = int(ep)
        seg = tokens_arr[prev:ep]
        mseg = mask_arr[prev:ep + 1]
        active = int(np.count_nonzero(mseg))
        if active < min_active:
            min_active = active
        decoded = ENCODING.decode(seg.tolist())
        if "\r" in decoded:
            cr_count += 1
        assert "\nAssistant: " in decoded, f"Missing marker in sample: {decoded[:120]!r}"
        assert active >= 12, f"Response too short ({active} tok)"
        prev = ep + 1
    assert cr_count == 0, f"Found {cr_count} carriage returns!"
    if args.latex_free:
        bad_src = [s for _, _, s in all_ex if any(sub in s.lower() for sub in EXCLUDED_SOURCE_SUBSTRS)]
        assert not bad_src, f"Found excluded math sources: {bad_src[:5]}"
        full_latex_hits = 0
        prev_l = 0
        for ep in eot_pos:
            ep = int(ep)
            txt = ENCODING.decode(tokens_arr[prev_l:ep].tolist())
            if "\\boxed{" in txt or "Let's denote" in txt or "Let’s denote" in txt:
                full_latex_hits += 1
            prev_l = ep + 1
        assert full_latex_hits == 0, f"Found {full_latex_hits} LaTeX hits!"
    # Check exact single-turn prompt token tail matches evaluate_jarvis.py
    probe = ENCODING.encode_ordinary("User: Hello\nAssistant: ")
    assert probe[-4:] == ASSISTANT_MARKER, f"Marker mismatch: {probe[-4:]}"
    active_total = int(np.count_nonzero(mask_arr))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, tokens_arr, allow_pickle=False)
    np.save(mask_path, mask_arr, allow_pickle=False)
    with open(holdout_path, "w", encoding="utf-8", newline="\n") as f:
        for txt in chat_ho + code_ho:
            f.write(txt + "\n\n")
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            f"format={'chat-dominant-sft-v3-latex-free' if args.latex_free else 'chat-dominant-sft-v1'}\n"
            f"latex_free={int(args.latex_free)}\n"
            f"chat_source={SMOLTALK_REPO}\n"
            f"code_sources={PY_ALPACA_REPO},{PY_FLYTECH_REPO}\n"
            f"tokenizer=gpt2\n"
            f"tokens={total_tok}\n"
            f"chat_tokens={chat_tok}\n"
            f"code_tokens={code_tok}\n"
            f"chat_pct={100.0 * chat_tok / max(total_tok, 1):.2f}\n"
            f"code_pct={100.0 * code_tok / max(total_tok, 1):.2f}\n"
            f"active_response_tokens={active_total}\n"
            f"examples={len(all_ex)}\n"
            f"chat_examples={len(chat_ex)}\n"
            f"code_examples={len(code_ex)}\n"
            f"min_active_sample={min_active}\n"
            f"cr_count_sample={cr_count}\n"
            f"marker_tokens={ASSISTANT_MARKER}\n"
            f"target_mask={os.path.basename(mask_path)}\n"
        )

    print(
        f"[sft-chat] DONE: total={total_tok:,} ({chat_tok:,} chat [{100*chat_tok/total_tok:.1f}%] + "
        f"{code_tok:,} code [{100*code_tok/total_tok:.1f}%]), active={active_total:,} "
        f"({100*active_total/total_tok:.1f}%), examples={len(all_ex):,}, "
        f"min_active_500={min_active}, cr_500={cr_count} -> {out_path}",
        flush=True,
    )
    print("[sft-chat] Sample 0:\n" + ENCODING.decode(all_ex[0][0][:-1])[:350], flush=True)


if __name__ == "__main__":
    main()

# jarvis_engine/jarvis_agent.py
"""
Jarvis CodeAct Agentic AI Engine
================================
Unified CodeAct protocol (<thought> + <code> + <observation>) with:
1. Isolated Python subprocess execution (5s timeout) and workspace-scoped helpers:
   - read_file, write_file, list_dir, run_shell (gated by confirmation flag), web_search
2. Native CUDA JT2B inference with 6.28 KB CodeAct FSM logit bitmask & </code> stop trigger.
3. Multi-turn ReAct/CodeAct loop (up to max_turns=5) with failure-recovery observation feedback.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
import torch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CODE_EXECUTION_ENABLED = False
_SHELL_EXECUTION_ENABLED = False
JARVIS_ENGINE_PATH = os.path.join(WORKSPACE_ROOT, "jarvis_engine")
SPARSE_DIR = os.path.join(WORKSPACE_ROOT, "legacy_extensions", "sparse_model_cuda")
ATTN_DIR = os.path.join(WORKSPACE_ROOT, "legacy_extensions", "associative_attention_cuda")

for p in [WORKSPACE_ROOT, JARVIS_ENGINE_PATH, SPARSE_DIR, ATTN_DIR]:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from evaluate_jarvis import (
    get_autocast,
    get_native_engine,
    load_jarvis_model,
    load_jt2b_engine,
    resolve_default_ckpt,
    resolve_device,
    sample_next_token,
)
from tokenizer import ENCODING, StreamingDecoder

CODE_BLOCK_RE = re.compile(r"<code>\s*([\s\S]*?)</code>", re.IGNORECASE)
# All GPT-2 token prefixes ending with '</' + 'code' (8189) + '>' (29)
STOP_TOKEN_SEQS = [[p, 8189, 29] for p in (3556, 7359, 12240, 23984, 25970, 36475)]
# Keep exact User: ...\nAssistant:  template used during SFT (no unseen System: header by default)
SYSTEM_PROMPT = ""

# Subprocess helper prelude (workspace-scoped I/O + gated run_shell + web_search)
_HELPER_PRELUDE = r'''
import json, os, subprocess, urllib.parse, urllib.request

_WS_ROOT = os.path.realpath(os.environ["JARVIS_WS_ROOT"])
_ALLOW_SHELL = os.environ.get("JARVIS_ALLOW_SHELL", "0") == "1"

def _scoped(path):
    target = os.path.realpath(os.path.join(_WS_ROOT, path))
    if os.path.commonpath((_WS_ROOT, target)) != _WS_ROOT:
        raise ValueError(f"Path escapes workspace: {path}")
    return target

def list_dir(path="."):
    target = _scoped(path)
    if not os.path.isdir(target):
        raise FileNotFoundError(f"Directory not found: {path}")
    return sorted(os.listdir(target))

def read_file(path, max_lines=100):
    target = _scoped(path)
    with open(target, "r", encoding="utf-8", errors="replace") as f:
        lines = [f.readline() for _ in range(max_lines)]
    return "".join(lines)

def write_file(path, content):
    target = _scoped(path)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8", errors="replace") as f:
        f.write(str(content))
    return f"Wrote {len(str(content))} chars to {path}"

def run_shell(command, timeout=5):
    if not _ALLOW_SHELL:
        return "[Blocked: run_shell disabled without shell confirmation]"
    res = subprocess.run(
        command, shell=True, capture_output=True, text=True,
        timeout=timeout, cwd=_WS_ROOT
    )
    out = (res.stdout or "").strip()
    err = (res.stderr or "").strip()
    parts = [p for p in (out, f"[STDERR]: {err}" if err else "") if p]
    parts.append(f"(exit code: {res.returncode})")
    return "\n".join(parts)

def web_search(query, max_results=5):
    url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote(str(query)) + "&format=json&no_html=1"
    try:
        with urllib.request.urlopen(url, timeout=4) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        items = []
        if data.get("AbstractText"):
            items.append(data["AbstractText"])
        for t in data.get("RelatedTopics", [])[:max_results]:
            if isinstance(t, dict) and t.get("Text"):
                items.append(t["Text"])
        return "\n".join(items[:max_results]) if items else "No instant results found."
    except Exception as e:
        return f"[web_search error: {e}]"
'''


class AgentTools:
    """Sandboxed local execution helpers for Jarvis CodeAct Agent."""

    @staticmethod
    def _workspace_path(filepath: str) -> str:
        root = os.path.realpath(WORKSPACE_ROOT)
        target = os.path.realpath(os.path.join(root, filepath))
        if os.path.commonpath((root, target)) != root:
            raise ValueError("path must stay inside the workspace")
        return target

    @staticmethod
    def run_python(code: str, timeout: int = 5) -> str:
        if not _CODE_EXECUTION_ENABLED:
            return "[Blocked: Python execution disabled; pass --allow-exec or confirm YES at startup]"
        if not code.strip():
            return "[Error: Empty Python code]"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", suffix=".py", delete=False, encoding="utf-8", newline="\n"
            ) as tf:
                tf.write(_HELPER_PRELUDE + "\n# --- AGENT CODE ---\n" + code + "\n")
                tmp_path = tf.name
            env = os.environ.copy()
            env["JARVIS_WS_ROOT"] = WORKSPACE_ROOT
            env["JARVIS_ALLOW_SHELL"] = "1" if _SHELL_EXECUTION_ENABLED else "0"
            t0 = time.perf_counter()
            res = subprocess.run(
                [sys.executable, "-I", tmp_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=WORKSPACE_ROOT,
                env=env,
            )
            elapsed = time.perf_counter() - t0
            out = (res.stdout or "").strip()
            err = (res.stderr or "").strip()
            # Replace temp filename with <agent> for clean tracebacks
            if tmp_path:
                err = err.replace(tmp_path, "<agent>")
            parts = []
            if out:
                parts.append(out)
            if err:
                parts.append(err)
            if not parts:
                parts.append("[No output]")
            body = "\n".join(parts)
            if len(body) > 800:
                body = body[:797] + "..."
            return f"{body}\n(exit code: {res.returncode}, {elapsed:.2f}s)"
        except subprocess.TimeoutExpired:
            return f"[Error: Execution timed out after {timeout}s]"
        except Exception as e:
            return f"[Execution Error: {e}]"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def list_dir(path: str = ".") -> str:
        target = AgentTools._workspace_path(path)
        return str(sorted(os.listdir(target)))

    @staticmethod
    def read_file(filepath: str, max_lines: int = 100) -> str:
        target = AgentTools._workspace_path(filepath)
        if not os.path.exists(target):
            return f"[Error: File not found: {filepath}]"
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            return "".join(f.readline() for _ in range(max_lines)) or "[Empty file]"

    @staticmethod
    def write_file(filepath: str, content: str) -> str:
        target = AgentTools._workspace_path(filepath)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", errors="replace") as f:
            f.write(content)
        return f"[Success: Wrote {len(content)} characters to {filepath}]"

    @staticmethod
    def gpu_info() -> str:
        if not torch.cuda.is_available():
            return "No CUDA GPU detected."
        name = torch.cuda.get_device_name(0)
        alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        native_line = ""
        try:
            from jarvis_engine.cuda_engine import eng
            if eng is not None:
                mi = eng.memory_info()
                native_line = f"\nDevice Used: {mi['used_mb']} / {mi['total_mb']} MiB"
        except Exception:
            pass
        return f"GPU: {name}\nPyTorch Alloc: {alloc:.2f} GB{native_line}"


def extract_code_block(text: str):
    """Extract the last <code>...</code> payload emitted in a turn, or None."""
    matches = CODE_BLOCK_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def trim_context_for_rope(text: str, max_tokens: int = 384):
    """Keep prompt IDs bounded below rope_period=512 while preserving the latest observation."""
    ids = ENCODING.encode_ordinary(text)
    if len(ids) <= max_tokens:
        return ids
    # Keep first ~64 tokens (User request) + tail ~(max_tokens - 64) tokens
    head = ids[:64]
    tail = ids[-(max_tokens - 64):]
    return head + tail


class JarvisAgent:
    def __init__(self, model, enc, device="auto", ckpt_path=None, native_eng=None,
                 use_fsm=True, rep_penalty=1.2, max_history_tokens=480,
                 system_prompt=SYSTEM_PROMPT):
        self.model = model
        self.enc = enc
        self.device = resolve_device(device)
        self.ckpt_path = ckpt_path
        self.native_eng = native_eng
        self.auto_execute = True
        self.use_fsm = use_fsm
        self.rep_penalty = rep_penalty
        self.max_history_tokens = max_history_tokens
        self.system_prompt = system_prompt.strip()
        self.last_stats = {}
        self.history_text = ""
        self._pos = 0
        self._state_seeded = False

    def reset_conversation(self):
        """Clear rolling transcript and O(1) recurrent decode state."""
        self.history_text = ""
        self._pos = 0
        self._state_seeded = False
        if self.native_eng is not None and hasattr(self.native_eng, "reset_decode_state"):
            self.native_eng.reset_decode_state()
        if self.model is not None and hasattr(self.model, "reset_state"):
            self.model.reset_state()

    def _seed_if_needed(self, pending_new_tokens: int, max_tokens: int, native_eng):
        """Reset only on session start or when context would exceed max_history_tokens."""
        need_reset = (not self._state_seeded) or (
            self._pos + pending_new_tokens + max_tokens > self.max_history_tokens
        )
        if need_reset:
            native_eng.reset_decode_state()
            self._pos = 0
            self._state_seeded = True
            header = (self.system_prompt + "\n") if self.system_prompt else ""
            self.history_text = header
            return header, True
        return "", False

    def format_prompt(self, prompt: str) -> str:
        s = prompt.strip()
        if s.startswith("User:") or s.startswith("System:"):
            return s
        prefix = "" if (not self.history_text or self.history_text.endswith("\n")) else "\n"
        return f"{prefix}User: {s}\nAssistant: "

    def _generate_chunk(self, delta_text: str, max_tokens: int = 200, temp: float = 0.2):
        """Incrementally feed delta_text into O(1) recurrent state (no reset between turns)."""
        stop_texts = ["\nUser:", "<|endoftext|>"]
        delta_ids = self.enc.encode_ordinary(delta_text) if delta_text else []

        if self.device == "cuda" and torch.cuda.is_available():
            native_eng = self.native_eng or get_native_engine(self.ckpt_path)
            if native_eng is not None:
                self.native_eng = native_eng
                if hasattr(native_eng, "set_codeact_fsm"):
                    native_eng.set_codeact_fsm(bool(self.use_fsm))
                seed_prefix, did_reset = self._seed_if_needed(len(delta_ids), max_tokens, native_eng)
                if seed_prefix:
                    feed_text = seed_prefix + delta_text
                    feed_ids = self.enc.encode_ordinary(feed_text)
                else:
                    feed_text = delta_text
                    feed_ids = delta_ids
                if not feed_ids:
                    feed_ids = [self.enc.eot_token]

                # Track rolling transcript
                self.history_text += delta_text
                decoded_parts = []
                gen_ids = []
                decoder = StreamingDecoder(self.enc)
                stopped_text = False
                hit_code_close = False

                t0 = time.perf_counter()
                cur_tok = feed_ids[0]
                for idx, tid in enumerate(feed_ids):
                    is_last = (idx == len(feed_ids) - 1)
                    cur_tok = native_eng.decode_step(
                        tid, self._pos, temp, 0.9, 40, self.rep_penalty, is_last
                    )
                    self._pos += 1

                for _ in range(max_tokens):
                    if cur_tok == self.enc.eot_token:
                        break
                    gen_ids.append(cur_tok)
                    delta = decoder.push(cur_tok)
                    if delta:
                        decoded_parts.append(delta)
                        accum = "".join(decoded_parts)
                        for st in stop_texts:
                            if st in accum:
                                stopped_text = True
                                break
                        if stopped_text:
                            break
                        sys.stdout.write(delta)
                        sys.stdout.flush()

                    for seq in STOP_TOKEN_SEQS:
                        if len(gen_ids) >= len(seq) and gen_ids[-len(seq):] == seq:
                            hit_code_close = True
                            break
                    if hit_code_close:
                        native_eng.decode_step(
                            cur_tok, self._pos, temp, 0.9, 40, self.rep_penalty, False
                        )
                        self._pos += 1
                        break

                    next_tok = native_eng.decode_step(
                        cur_tok, self._pos, temp, 0.9, 40, self.rep_penalty, True
                    )
                    self._pos += 1
                    cur_tok = next_tok

                dt = time.perf_counter() - t0
                tail = decoder.finish()
                if tail and not stopped_text:
                    decoded_parts.append(tail)
                    sys.stdout.write(tail)
                    sys.stdout.flush()

                self.last_stats["tokens"] = self.last_stats.get("tokens", 0) + len(gen_ids)
                self.last_stats["time_s"] = self.last_stats.get("time_s", 0.0) + dt
                self.last_stats["pos"] = self._pos
                self.last_stats["reset"] = self.last_stats.get("reset", False) or did_reset

                text = "".join(decoded_parts)
                for st in stop_texts:
                    if st in text:
                        text = text.split(st, 1)[0]
                self.history_text += text
                return text

        # PyTorch fallback (uses full rolling history_text)
        if self.model is None:
            raise RuntimeError("Neither native CUDA engine nor PyTorch model is available.")
        if not self.history_text:
            self.history_text = (self.system_prompt + "\n") if self.system_prompt else ""
        self.history_text += delta_text
        ctx_ids = trim_context_for_rope(self.history_text, max_tokens=self.max_history_tokens)
        self.model.eval()
        self.model.reset_state()
        context = torch.tensor(ctx_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        with get_autocast(self.device):
            logits, _ = self.model(context, persist_state=True)
        next_tok = sample_next_token(
            logits[:, -1, :].float(), temperature=temp, top_k=40, top_p=0.9,
            repetition_penalty=self.rep_penalty, prev_tokens=ctx_ids, no_repeat_ngram_size=4,
        )
        decoded_parts = []
        decoder = StreamingDecoder(self.enc)
        token_ids = []
        for _ in range(max_tokens):
            tid = next_tok.item()
            if tid == self.enc.eot_token:
                break
            token_ids.append(tid)
            delta = decoder.push(tid)
            if delta:
                decoded_parts.append(delta)
                sys.stdout.write(delta)
                sys.stdout.flush()
            accum = "".join(decoded_parts)
            if "</code>" in accum or any(st in accum for st in stop_texts):
                break
            with get_autocast(self.device):
                logits, _ = self.model(next_tok, persist_state=True)
            next_tok = sample_next_token(
                logits[:, -1, :].float(), temperature=temp, top_k=40, top_p=0.9,
                repetition_penalty=self.rep_penalty, prev_tokens=ctx_ids + token_ids,
                no_repeat_ngram_size=4,
            )
        tail = decoder.finish()
        if tail:
            decoded_parts.append(tail)
            sys.stdout.write(tail)
            sys.stdout.flush()
        self.model.reset_state()
        text = "".join(decoded_parts)
        for st in stop_texts:
            if st in text:
                text = text.split(st, 1)[0]
        self.history_text += text
        return text

    def run_agentic_turn(self, user_query: str, max_turns: int = 5,
                         max_tokens_per_turn: int = 200, temp: float = 0.2):
        """Run full CodeAct loop preserving rolling transcript & O(1) recurrent state across turns."""
        self.last_stats = {"tokens": 0, "time_s": 0.0, "turns": 0, "tool_calls": 0, "pos": self._pos, "reset": False}
        delta_text = self.format_prompt(user_query)
        transcript = [delta_text]
        print(f"\n[JARVIS AGENT] {user_query}")
        print("Assistant: ", end="", flush=True)

        for turn in range(1, max_turns + 1):
            self.last_stats["turns"] = turn
            chunk = self._generate_chunk(delta_text, max_tokens=max_tokens_per_turn, temp=temp)
            transcript.append(chunk)

            code = extract_code_block(chunk)
            if code is None or not self.auto_execute:
                if not chunk.endswith("\n"):
                    self.history_text += "\n"
                print()
                break

            self.last_stats["tool_calls"] += 1
            obs = AgentTools.run_python(code, timeout=5)
            obs_block = f"\n<observation>\n{obs}\n</observation>\n"
            sys.stdout.write(obs_block)
            sys.stdout.flush()
            delta_text = obs_block
            transcript.append(obs_block)

            if turn == max_turns:
                print("\n[Reached max_turns=5]")

        toks = self.last_stats["tokens"]
        ts = self.last_stats["time_s"]
        if ts > 0:
            self.last_stats["tok_per_s"] = toks / ts
        return "".join(transcript)


def run_interactive_agent():
    global _CODE_EXECUTION_ENABLED, _SHELL_EXECUTION_ENABLED
    parser = argparse.ArgumentParser(description="Jarvis CodeAct Agentic AI Terminal")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint (.jt2b or .ckpt)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--prompt", action="append", default=None,
                        help="Run task(s) non-interactively (repeat --prompt for multi-turn session)")
    parser.add_argument("--auto", action="store_true", default=False, help="Auto-execute <code> blocks")
    parser.add_argument("--allow-exec", action="store_true", default=False,
                        help="Enable sandboxed Python subprocess execution (5s timeout)")
    parser.add_argument("--allow-shell", action="store_true", default=False,
                        help="Allow run_shell() inside Python tool blocks")
    parser.add_argument("--no-fsm", action="store_true", default=False,
                        help="Disable CodeAct FSM logit bitmask")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--max-history-tokens", type=int, default=480)
    parser.add_argument("--temp", type=float, default=0.2)
    parser.add_argument("--rep-penalty", type=float, default=1.2)
    args = parser.parse_args()

    if args.prompt is not None:
        _CODE_EXECUTION_ENABLED = bool(args.allow_exec)
        _SHELL_EXECUTION_ENABLED = bool(args.allow_shell)
    else:
        try:
            answer = input(
                "Allow model-generated Python and shell commands for this session? "
                "They run with your user account permissions. Type y/YES to enable: "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        enabled = answer.strip().lower() in ("yes", "y")
        _CODE_EXECUTION_ENABLED = enabled or bool(args.allow_exec)
        _SHELL_EXECUTION_ENABLED = enabled or bool(args.allow_shell)
        if not _CODE_EXECUTION_ENABLED:
            print("Python/shell execution disabled for this session.")

    device = resolve_device(args.device)
    resolved_hint = resolve_default_ckpt(args.ckpt)
    if device == "cuda" and resolved_hint and resolved_hint.endswith(".jt2b"):
        native_eng, manifest = load_jt2b_engine(resolved_hint)
        model, ckpt_path, step = None, resolved_hint, manifest.get("step", 0)
    else:
        model, ckpt_path, step = load_jarvis_model(args.ckpt, device=device)
        native_eng = None

    agent = JarvisAgent(
        model, ENCODING, device=device, ckpt_path=ckpt_path,
        native_eng=native_eng, use_fsm=not args.no_fsm, rep_penalty=args.rep_penalty,
        max_history_tokens=args.max_history_tokens,
    )
    agent.auto_execute = args.auto or (args.prompt is not None and _CODE_EXECUTION_ENABLED)

    if args.prompt is not None:
        for p in args.prompt:
            agent.run_agentic_turn(
                p, max_turns=args.max_turns,
                max_tokens_per_turn=args.max_tokens, temp=args.temp,
            )
            s = agent.last_stats
            print(
                f"[stats] turns={s.get('turns',0)} tool_calls={s.get('tool_calls',0)} "
                f"tokens={s.get('tokens',0)} pos={s.get('pos',0)} reset={s.get('reset',False)} "
                f"time={s.get('time_s',0):.2f}s tok/s={s.get('tok_per_s',0):.1f}"
            )
        return

    print("\n" + "=" * 60)
    print("              JARVIS CODEACT AGENTIC TERMINAL               ")
    print("=" * 60)
    print("Helpers inside <code>: read_file, write_file, list_dir, run_shell, web_search")
    print("Commands: /tools  /gpu  /reset  /auto [on/off]  /exit")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("JarvisAgent> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Jarvis Agent.")
            break
        if not query:
            continue
        if query in ("/exit", "/quit"):
            break
        elif query == "/tools":
            print("Helpers: read_file, write_file, list_dir, run_shell, web_search (5s timeout)")
            continue
        elif query == "/gpu":
            print(AgentTools.gpu_info())
            continue
        elif query == "/reset":
            agent.reset_conversation()
            print("[State] Conversation transcript and recurrent state cleared.")
            continue
        elif query.startswith("/auto"):
            parts = query.split()
            agent.auto_execute = not (len(parts) > 1 and parts[1].lower() in ("off", "false", "0"))
            print(f"[Auto-execution: {'ON' if agent.auto_execute else 'OFF'}]")
            continue
        agent.run_agentic_turn(
            query, max_turns=args.max_turns,
            max_tokens_per_turn=args.max_tokens, temp=args.temp,
        )
        print()


if __name__ == "__main__":
    run_interactive_agent()

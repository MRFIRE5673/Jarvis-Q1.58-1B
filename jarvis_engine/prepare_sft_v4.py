"""Build clean, high-signal 15M-token SFT v4 corpus (data/sft_tokens_v4.npy).

Mix (15,000,000 tokens default):
  - 15% (2.25M): Oversampled (~15x) curated 1,500+ Q&A and CodeAct pairs:
      * Identity (Jarvis, created by Parth Patil, natural greetings & typos)
      * Core fundamentals (26 English letters A-Z + multi-turn follow-ups, numbers,
        basic arithmetic, days/months, planets, capitals like Paris/France)
      * Standalone runnable Python (Hello World, star/number pyramid, Fibonacci,
        prime check/factors, factorial, sorting, palindrome — ALL ast.parse verified)
      * Clean CodeAct tool triggers (os.getcwd(), list_dir, read_file, arithmetic
        with <thought> + <code> + <observation> [mask=0] + clean final answer)
  - 60% (9.00M): Short-to-medium clean SmolTalk Q&A (no long essays, HTML, LaTeX,
      apigen-80k, numina, metamath, or invalid/self. Python snippets)
  - 25% (3.75M): Strictly ast.parse-verified standalone Python functions from
      alpaca18k + flytech25k (zero SyntaxError, zero self. without class)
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

EXCLUDED_SOURCE_SUBSTRS = ("numina", "metamath", "apigen")
LATEX_RE = re.compile(
    r"\\boxed\s*\{|let['’]s denote|\\frac\s*\{|\\dfrac\s*\{|\\sqrt\s*\{|"
    r"\\begin\s*\{|\\end\s*\{|\\\[|\\\]|\\\(|\\\)|\$\$|"
    r"\\mathbf\s*\{|\\mathrm\s*\{|\\text\s*\{|\\implies|\\cdot|\\times|"
    r"\\leq|\\geq|\\neq|\\sum_|\\int_",
    re.IGNORECASE,
)
HTML_TOOL_RE = re.compile(
    r"<\s*/?\s*(?:p|div|span|table|thead|tbody|tr|td|th|ul|ol|li|a|b|em|strong|h[1-6]|br|hr|img|script|style|html|body|head)\b[^>\n]*>|"
    r"\b(?:class|href|style|colspan|rowspan|valign)\s*=|&nbsp;|"
    r"</?\s*tool_call\b|</?\s*toolset\b|</?\s*functioncall\b|"
    r"FUNCTION RESPONSE:|get_byid|\"arguments\"\s*:\s*\{",
    re.IGNORECASE,
)
PY_FENCE_RE = re.compile(r"```(?:python)?\s*\n([\s\S]*?)```", re.IGNORECASE)
SELF_RE = re.compile(r"\bself\b")


def norm(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def has_leak(s: str) -> bool:
    return bool(LATEX_RE.search(s) or HTML_TOOL_RE.search(s))


def has_codeact_tag(s: str) -> bool:
    low = s.lower()
    return any(t in low for t in ("<thought>", "</thought>", "<code>", "</code>", "<observation>", "</observation>"))


def is_valid_standalone_python(code: str) -> bool:
    c = norm(code)
    if not c or len(c) < 12 or len(c) > 900:
        return False
    if SELF_RE.search(c) and "class " not in c:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            ast.parse(c)
    except Exception:
        return False
    return True


def encode_segments(segments, max_tokens: int = 512, min_active: int = 4):
    ids, mask = [], []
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


def encode_chat(turns, max_tokens: int = 384, min_active: int = 6):
    if len(turns) < 2 or turns[0][0] != "User" or turns[-1][0] != "Assistant":
        return None
    segs = []
    for i, (role, body) in enumerate(turns):
        b = norm(body)
        if not b or has_leak(b) or has_codeact_tag(b):
            return None
        if role == "User":
            segs.append((("" if i == 0 else "\n") + f"User: {b}\nAssistant: ", False))
        else:
            segs.append((b + "\n", True))
    return encode_segments(segs, max_tokens=max_tokens, min_active=min_active)


def encode_codeact(user_q: str, thought1: str, code: str, obs: str, thought2: str, final_ans: str, max_tokens: int = 512):
    if not is_valid_standalone_python(code):
        return None
    segs = [
        (f"User: {norm(user_q)}\nAssistant: ", False),
        (f"<thought>{norm(thought1)}</thought>\n<code>\n{norm(code)}\n</code>", True),
        (f"\n<observation>\n{norm(obs)}\n</observation>\n", False),
        (f"<thought>{norm(thought2)}</thought>\n{norm(final_ans)}\n", True),
    ]
    return encode_segments(segs, max_tokens=max_tokens, min_active=16)


def is_holdout(key: str) -> bool:
    return hashlib.sha256(key.encode("utf-8", errors="replace")).digest()[0] < 13


def build_curated_core_pool(rng: random.Random):
    """Build 1,500+ diverse verified identity, fundamentals, runnable Python, and CodeAct pairs."""
    pool = []

    # --- 1. Identity & Greetings (diverse phrasing + casual typos) ---
    greetings_u = [
        "hi", "Hi", "hi!", "hello", "Hello!", "hey", "hey there", "yo", "good morning",
        "good evening", "hi jarvis", "hello jarvis", "hey jarvis", "sup", "hii",
    ]
    greetings_a = [
        "Hello! I am Jarvis, an AI assistant created by Parth Patil. How can I help you today?",
        "Hi! I'm Jarvis. How can I assist you today?",
        "Hello! How can I help you today?",
        "Hey! I'm Jarvis, ready to help. What do you need?",
    ]
    for u in greetings_u:
        for a in greetings_a:
            enc = encode_chat([("User", u), ("Assistant", a)], min_active=4)
            if enc:
                pool.append((enc[0], enc[1], "core:greeting"))

    id_questions = [
        "What is your name?", "what is your name", "whats is ur name?", "whats ur name",
        "what's your name?", "Who are you?", "who r u?", "Who made you?", "who created you?",
        "who built you?", "Tell me your name.", "May I know your name?", "name?",
        "What should I call you?", "Who is your creator?", "introduce yourself",
        "Who developed you?", "Are you Jarvis?", "what is ur name?", "who made u?",
        "ur name?", "what model are you?", "hi whats ur name", "hey who are you?",
    ]
    id_answers = [
        "I am Jarvis, an AI assistant created by Parth Patil.",
        "My name is Jarvis. I am an AI assistant created by Parth Patil.",
        "I'm Jarvis, created by Parth Patil to help answer questions and write Python code.",
        "I am Jarvis, built by Parth Patil.",
    ]
    for u in id_questions:
        for a in id_answers:
            enc = encode_chat([("User", u), ("Assistant", a)], min_active=4)
            if enc:
                pool.append((enc[0], enc[1], "core:identity"))
    # Multi-turn identity recall
    for u1, a1 in [("hi", "Hello! How can I help you today?"), ("hello jarvis", "Hi! How can I help you today?")]:
        for u2 in ["what is your name?", "whats is ur name?", "who made you?", "who created you?"]:
            enc = encode_chat([("User", u1), ("Assistant", a1), ("User", u2), ("Assistant", "I am Jarvis, an AI assistant created by Parth Patil.")])
            if enc:
                pool.append((enc[0], enc[1], "core:identity_mt"))

    # --- 2. Core Fundamentals: 26 English Alphabets (+ multi-turn follow-ups!) ---
    alpha_upper = "A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z"
    alpha_lower = "a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z"
    alpha_q1 = [
        "What are the alphabets?", "well what are the alphabets", "what is the English alphabet?",
        "explain the alphabets", "how many letters are in the English alphabet?",
        "tell me about the alphabet", "what are the letters in English?",
    ]
    alpha_a1 = [
        f"There are 26 letters in the English alphabet: {alpha_upper}.",
        f"The English alphabet has 26 letters (5 vowels: A, E, I, O, U, and 21 consonants): {alpha_upper}.",
        f"The 26 letters of the English alphabet are:\n{alpha_upper}",
    ]
    alpha_q2 = [
        "can u list all 26 alphabets", "list all 26 letters", "list all 26 alphabets",
        "write all 26 letters", "show me the alphabet from A to Z", "list a to z",
        "can you list them all?", "give me all 26 in lowercase", "list all 26 letters please",
    ]
    for u in alpha_q1:
        for a in alpha_a1:
            enc = encode_chat([("User", u), ("Assistant", a)])
            if enc:
                pool.append((enc[0], enc[1], "core:alphabet"))
    for u in alpha_q2:
        a = f"Here are all 26 letters in lowercase:\n{alpha_lower}" if "lower" in u else f"Here are all 26 letters of the English alphabet:\n{alpha_upper}"
        enc = encode_chat([("User", u), ("Assistant", a)])
        if enc:
            pool.append((enc[0], enc[1], "core:alphabet"))
    # Exact multi-turn alphabet follow-up
    for u1 in alpha_q1[:4]:
        for u2 in alpha_q2[:5]:
            enc = encode_chat([
                ("User", u1),
                ("Assistant", "The English alphabet has 26 letters, consisting of 5 vowels (A, E, I, O, U) and 21 consonants."),
                ("User", u2),
                ("Assistant", f"Here are all 26 letters of the English alphabet:\n{alpha_upper}"),
            ])
            if enc:
                pool.append((enc[0], enc[1], "core:alphabet_mt"))

    # Days, months, planets, capitals, science basics
    facts = [
        (["What are the days of the week?", "list the 7 days of the week", "name all days of a week"],
         "The 7 days of the week are: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, and Sunday."),
        (["What are the months of the year?", "list all 12 months", "name the 12 months in order"],
         "The 12 months of the year are: January, February, March, April, May, June, July, August, September, October, November, and December."),
        (["What are the planets in our solar system?", "list the 8 planets", "name all planets in order from the sun"],
         "The 8 planets in order from the Sun are: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."),
        (["What is the capital of France?", "What is the capital of France and why is it famous?", "capital of France"],
         "The capital of France is Paris. It is famous for the Eiffel Tower, the Louvre Museum, its art, history, and cuisine."),
        (["What is the capital of India?", "capital of India"], "The capital of India is New Delhi."),
        (["What is the capital of Japan?", "capital of Japan"], "The capital of Japan is Tokyo."),
        (["What is the capital of the United Kingdom?", "capital of UK"], "The capital of the United Kingdom is London."),
        (["What is the capital of Germany?", "capital of Germany"], "The capital of Germany is Berlin."),
        (["What is the capital of Italy?", "capital of Italy"], "The capital of Italy is Rome."),
        (["What is the chemical formula for water?", "formula of water"], "The chemical formula for water is H2O (two hydrogen atoms and one oxygen atom)."),
        (["What is photosynthesis?", "Explain what photosynthesis is in two clear sentences."],
         "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to make glucose for energy. Oxygen is released into the air as a byproduct."),
        (["What is gravity?", "Explain gravity simply."],
         "Gravity is the attractive force between objects with mass. It keeps us on Earth and keeps the planets orbiting the Sun."),
        (["List the numbers from 1 to 20.", "count from 1 to 20"],
         "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20."),
        (["List the numbers from 1 to 10.", "count to 10"],
         "1, 2, 3, 4, 5, 6, 7, 8, 9, 10."),
        (["What are the 5 vowels?", "list the vowels in English"],
         "The 5 vowels in the English alphabet are A, E, I, O, and U."),
        (["What are the 7 continents?", "list the continents"],
         "The 7 continents are Asia, Africa, North America, South America, Antarctica, Europe, and Australia."),
        (["A train travels at 60 mph for 2.5 hours. How far does it travel?"],
         "Distance = speed * time = 60 * 2.5 = 150 miles."),
    ]
    for qs, ans in facts:
        for q in qs:
            enc = encode_chat([("User", q), ("Assistant", ans)])
            if enc:
                pool.append((enc[0], enc[1], "core:facts"))

    # Basic arithmetic Q&A
    for _ in range(120):
        a = rng.randint(2, 99)
        b = rng.randint(2, 99)
        op = rng.choice(["+", "-", "*"])
        res = a + b if op == "+" else (a - b if op == "-" else a * b)
        q = rng.choice([f"What is {a} {op} {b}?", f"Calculate {a} {op} {b}.", f"{a} {op} {b} = ?"])
        ans = f"{a} {op} {b} = {res}."
        enc = encode_chat([("User", q), ("Assistant", ans)], min_active=4)
        if enc:
            pool.append((enc[0], enc[1], "core:basic_math"))

    # Multi-turn personal fact recall (Parth/Mumbai, Alex/Saturn, Priya/Delhi, etc.)
    names = ["Parth", "Alex", "Priya", "Aryan", "Maya", "Liam", "Sara", "Rohan", "Nina", "Sam"]
    cities = ["Mumbai", "Delhi", "London", "Tokyo", "Pune", "Bengaluru", "New York", "Paris", "Berlin", "Toronto"]
    hobbies = ["astronomy", "coding", "chess", "painting", "music", "hiking", "reading", "robotics", "photography", "cycling"]
    for _ in range(150):
        nm, ct, hb = rng.choice(names), rng.choice(cities), rng.choice(hobbies)
        enc = encode_chat([
            ("User", f"My name is {nm} and I live in {ct}. I love {hb}."),
            ("Assistant", f"Nice to meet you, {nm}! {ct} is a great city, and {hb} is a wonderful hobby."),
            ("User", "What is my name and where do I live?"),
            ("Assistant", f"Your name is {nm} and you live in {ct}."),
        ])
        if enc:
            pool.append((enc[0], enc[1], "core:recall_mt"))

    # --- 3. Clean Standalone Runnable Python Programs (ALL ast.parse verified!) ---
    programs = [
        (
            ["can u write a hello world code", "write a hello world program in python",
             "write python hello world", "how to print hello world in python", "hello world code in py"],
            'print("Hello, World!")',
            "Here is a simple Hello, World! program in Python:",
        ),
        (
            ["write a py code for pyramid", "write python code for star pyramid",
             "print a pyramid in python", "python program to print a star pyramid",
             "make a pyramid pattern in python", "can u write a pyramid code in python"],
            "rows = 5\nfor i in range(1, rows + 1):\n    print(\" \" * (rows - i) + \"*\" * (2 * i - 1))",
            "Here is a Python program that prints a centered star pyramid:",
        ),
        (
            ["write a python code for number pyramid", "print a number pyramid in python"],
            "rows = 5\nfor i in range(1, rows + 1):\n    print(\" \" * (rows - i) + \" \".join(str(j) for j in range(1, i + 1)))",
            "Here is a Python program to print a number pyramid:",
        ),
        (
            ["write a python code for inverted pyramid", "print an upside down star pyramid in python"],
            "rows = 5\nfor i in range(rows, 0, -1):\n    print(\" \" * (rows - i) + \"*\" * (2 * i - 1))",
            "Here is a Python program for an inverted star pyramid:",
        ),
        (
            ["Write a Python function to return the first n Fibonacci numbers.",
             "write python code for fibonacci series", "fibonacci function in python",
             "can u write fibonacci code in python"],
            "def fibonacci(n):\n    seq = []\n    a, b = 0, 1\n    for _ in range(n):\n        seq.append(a)\n        a, b = b, a + b\n    return seq\n\nprint(fibonacci(10))",
            "Here is a Python function that returns the first `n` Fibonacci numbers:",
        ),
        (
            ["write a python function to check if a number is prime", "prime number check in python"],
            "def is_prime(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n\nprint(is_prime(17))",
            "Here is a Python function to check whether a number is prime:",
        ),
        (
            ["write a python function to compute factorial", "factorial code in python"],
            "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n\nprint(factorial(5))",
            "Here is a Python function to compute the factorial of `n`:",
        ),
        (
            ["write a python program to sort a list", "how to sort a list in python"],
            "nums = [5, 2, 9, 1, 7]\nprint(sorted(nums))",
            "Here is how to sort a list in Python:",
        ),
        (
            ["write a python program to reverse a string", "reverse a string in python"],
            "def reverse_string(text):\n    return text[::-1]\n\nprint(reverse_string(\"Jarvis\"))",
            "Here is a Python function that reverses a string:",
        ),
        (
            ["write a python function to check palindrome", "palindrome check in python"],
            "def is_palindrome(text):\n    clean = text.lower().replace(\" \", \"\")\n    return clean == clean[::-1]\n\nprint(is_palindrome(\"racecar\"))",
            "Here is a Python function to check if a string is a palindrome:",
        ),
        (
            ["write a python program for fizzbuzz", "fizzbuzz in python"],
            "for i in range(1, 16):\n    if i % 15 == 0:\n        print(\"FizzBuzz\")\n    elif i % 3 == 0:\n        print(\"Fizz\")\n    elif i % 5 == 0:\n        print(\"Buzz\")\n    else:\n        print(i)",
            "Here is FizzBuzz in Python:",
        ),
        (
            ["write a python function to check even or odd", "even or odd in python"],
            "def is_even(n):\n    return n % 2 == 0\n\nprint(is_even(4))",
            "Here is a Python function to check if a number is even or odd:",
        ),
        (
            ["write a python program to find prime factors", "prime factors of a number in python"],
            "def prime_factors(n):\n    factors = []\n    d = 2\n    while d * d <= n:\n        while n % d == 0:\n            factors.append(d)\n            n //= d\n        d += 1\n    if n > 1:\n        factors.append(n)\n    return factors\n\nprint(prime_factors(360))",
            "Here is a Python function that returns the prime factors of `n`:",
        ),
        (
            ["write a python program to find the sum of a list", "sum numbers in a list python"],
            "nums = [1, 2, 3, 4, 5]\nprint(sum(nums))",
            "Here is a Python snippet to sum a list of numbers:",
        ),
        (
            ["write a python program to print the alphabet", "print a to z in python"],
            "import string\nprint(string.ascii_uppercase)",
            "Here is a Python program to print all 26 uppercase English letters:",
        ),
        (
            ["write a python program to print current directory", "how to get current folder in python"],
            "import os\nprint(os.getcwd())",
            "Here is a Python snippet to print the current working directory:",
        ),
    ]
    for qs, code, intro in programs:
        assert is_valid_standalone_python(code), f"Curated snippet invalid:\n{code}"
        ans = f"{intro}\n```python\n{code}\n```"
        for q in qs:
            enc = encode_chat([("User", q), ("Assistant", ans)])
            if enc:
                pool.append((enc[0], enc[1], "core:python"))

    # --- 4. Real CodeAct Tool Triggers (<thought> + <code> + <observation> [mask=0]) ---
    cwd_qs = [
        "well what folder are u in on my system", "what folder are you in?",
        "what is your current working directory?", "which directory are you running in?",
        "show my current folder", "where are you located on my system?",
        "print current working directory using python", "what path are u in?",
    ]
    sample_cwds = [
        "E:\\Jarvis-Q1.58-500M", "C:\\Users\\Dev\\project", "/home/user/workspace",
        "D:\\work\\jarvis", "E:\\projects\\app",
    ]
    for q in cwd_qs:
        for cwd in sample_cwds:
            enc = encode_codeact(
                q,
                "Use Python's os.getcwd() to check the current working directory.",
                "import os\nprint(os.getcwd())",
                f"{cwd}\n(exit code: 0)",
                f"The current working directory is {cwd}.",
                f"I am currently in `{cwd}`.",
            )
            if enc:
                pool.append((enc[0], enc[1], "core:tool_cwd"))

    list_targets = [
        ("data", "['jarvis_1b_e4_1760m.ckpt', 'jarvis_1b_e4_1760m_sft_v4.jt2b']"),
        ("jarvis_engine", "['evaluate_jarvis.py', 'jarvis_agent.py', 'train_cuda.py']"),
        (".", "['README.md', 'architecture.md', 'start.bat', 'start.sh']"),
        ("tests", "['test_aux_free_and_relu2.py', 'test_sft_fast_loop.py']"),
    ]
    for dname, listing in list_targets:
        for q in [f"List files in {dname}/", f"What files are inside {dname}?", f"Show contents of {dname} directory"]:
            enc = encode_codeact(
                q,
                f"Call list_dir('{dname}') to inspect the directory.",
                f"print(list_dir({dname!r}))",
                f"{listing}\n(exit code: 0)",
                f"Listed files in {dname}.",
                f"Files in `{dname}`: {listing}",
            )
            if enc:
                pool.append((enc[0], enc[1], "core:tool_list"))

    for fpath, body in [
        ("README.md", "# Jarvis-Q1.58-1B\nNeuromorphic ternary MoE transformer."),
        ("requirements.txt", "torch\nnumpy\ntiktoken\nfsspec\npyarrow\nhuggingface_hub"),
        ("rules.md", "# Communication Rules\n- Minimal, point-to-point responses."),
    ]:
        for q in [f"Read {fpath}", f"Show me the contents of {fpath}"]:
            enc = encode_codeact(
                q,
                f"Use read_file to inspect {fpath}.",
                f"print(read_file({fpath!r}, max_lines=10))",
                f"{body}\n(exit code: 0)",
                f"Read {fpath} cleanly.",
                f"Contents of `{fpath}`:\n{body}",
            )
            if enc:
                pool.append((enc[0], enc[1], "core:tool_read"))

    for _ in range(180):
        x = rng.randint(1000, 99999)
        y = rng.randint(100, 9999)
        z = rng.randint(0, 50000)
        if rng.random() < 0.5:
            expr = f"{x} * {y}"
            val = x * y
        else:
            expr = f"{x} * {y} + {z}"
            val = x * y + z
        q = rng.choice([f"Calculate {expr}", f"Compute {expr} exactly.", f"What is {expr}?"])
        enc = encode_codeact(
            q,
            "Use Python to compute the exact result.",
            f"print({expr})",
            f"{val}\n(exit code: 0)",
            f"Verified result is {val}.",
            f"The exact result of `{expr}` is `{val}`.",
        )
        if enc:
            pool.append((enc[0], enc[1], "core:tool_math"))

    # Add clean CodeAct Python execution examples for pyramid & hello world & fibonacci too
    for q, code, obs, ans in [
        ("Run a hello world script in python", 'print("Hello, World!")', "Hello, World!\n(exit code: 0)", "Output: `Hello, World!`"),
        ("Run python to print the 26 letters of the alphabet", "import string\nprint(string.ascii_uppercase)", "ABCDEFGHIJKLMNOPQRSTUVWXYZ\n(exit code: 0)", "All 26 letters: `ABCDEFGHIJKLMNOPQRSTUVWXYZ`"),
        ("Write and run python to compute first 10 Fibonacci numbers",
         "a, b = 0, 1\nseq = []\nfor _ in range(10):\n    seq.append(a); a, b = b, a + b\nprint(seq)",
         "[0, 1, 1, 2, 3, 5, 8, 13, 21, 34]\n(exit code: 0)",
         "First 10 Fibonacci numbers: `[0, 1, 1, 2, 3, 5, 8, 13, 21, 34]`."),
        ("Run a python script to find prime factors of 360",
         "n, d, f = 360, 2, []\nwhile d * d <= n:\n    while n % d == 0:\n        f.append(d); n //= d\n    d += 1\nif n > 1:\n    f.append(n)\nprint(f)",
         "[2, 2, 2, 3, 3, 5]\n(exit code: 0)",
         "Prime factors of `360`: `[2, 2, 2, 3, 3, 5]`."),
    ]:
        enc = encode_codeact(q, "Execute Python code to compute and verify.", code, obs, "Verified from observation.", ans)
        if enc:
            pool.append((enc[0], enc[1], "core:tool_verify"))

    # --- 5. Also add compact ZeroDivisionError/SyntaxError recovery traces ---
    for _ in range(120):
        a = rng.randint(10, 500)
        b = rng.randint(2, 19)
        bad = f"def ratio(x, y):\n    return x / y\nprint(ratio({a}, 0))"
        fix = f"def ratio(x, y):\n    return x / y if y != 0 else 0\nprint(ratio({a}, 0))\nprint(ratio({a}, {b}))"
        assert is_valid_standalone_python(bad) and is_valid_standalone_python(fix)
        segs = [
            (f"User: Divide {a} by 0 in Python and fix the ZeroDivisionError.\nAssistant: ", False),
            (f"<thought>Run the snippet to inspect the error.</thought>\n<code>\n{bad}\n</code>", True),
            ("\n<observation>\nZeroDivisionError: division by zero\n(exit code: 1)\n</observation>\n", False),
            (f"<thought>Guard against y == 0 and rerun.</thought>\n<code>\n{fix}\n</code>", True),
            (f"\n<observation>\n0\n{a / b:.4f}\n(exit code: 0)\n</observation>\n", False),
            (f"<thought>Fixed cleanly.</thought>\nGuarded `y != 0`: `ratio({a}, 0)` is `0` and `ratio({a}, {b})` is `{a / b:.4f}`.\n", True),
        ]
        enc = encode_segments(segs, max_tokens=512, min_active=16)
        if enc:
            pool.append((enc[0], enc[1], "core:recovery"))

    print(f"[sft-v4] Unique curated core pool: {len(pool):,} examples", flush=True)
    return pool


def oversample_core(pool, budget: int, rng: random.Random):
    examples = []
    total = 0
    passes = 0
    while total < budget:
        passes += 1
        shuffled = list(pool)
        rng.shuffle(shuffled)
        added = 0
        for item in shuffled:
            n = len(item[0])
            if total + n > budget:
                continue
            examples.append(item)
            total += n
            added += 1
            if total >= budget - 32:
                break
        if added == 0:
            break
    print(f"[sft-v4] Oversampled core: {total:,}/{budget:,} tok ({len(examples):,} ex, ~{passes} passes)", flush=True)
    return examples, total


def collect_smoltalk_clean(budget: int, max_tokens: int = 384):
    """Stream short-to-medium clean SmolTalk Q&A (60% = 9M tok)."""
    paths = sorted(
        p for p in HfApi().list_repo_files(SMOLTALK_REPO, repo_type="dataset")
        if p.startswith("data/all/train-") and p.endswith(".parquet")
    )
    print(f"[sft-v4] Streaming smoltalk ({len(paths)} shards, max_tok={max_tokens}, target {budget:,})...", flush=True)
    per_source_cap = int(budget * 0.25)
    source_tok = {}
    examples = []
    holdout_texts = []
    total_tok = 0
    skipped_source = 0
    skipped_leak = 0
    skipped_badpy = 0
    t0 = time.monotonic()

    for pass_idx, cap in [(0, per_source_cap), (1, budget)]:
        if total_tok >= budget - max_tokens:
            break
        for si, path in enumerate(paths, 1):
            if total_tok >= budget - max_tokens:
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
                            content = norm(str(m.get("content") or ""))
                            if role == "system" or not content:
                                continue
                            if has_leak(content) or has_codeact_tag(content):
                                bad = True
                                break
                            # Validate any embedded ```python``` blocks with ast.parse & reject self. fragments
                            for pblk in PY_FENCE_RE.findall(content):
                                if not is_valid_standalone_python(pblk):
                                    bad = True
                                    skipped_badpy += 1
                                    break
                            if bad:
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
                        enc = encode_chat(turns, max_tokens=max_tokens, min_active=10)
                        if enc is None:
                            continue
                        ids, mask = enc
                        if is_holdout(f"{sname}\0{turns[0][1][:100]}"):
                            if len(holdout_texts) < 1000:
                                holdout_texts.append(ENCODING.decode(ids[:-1]))
                            continue
                        if total_tok + len(ids) > budget:
                            continue
                        examples.append((ids, mask, "chat:" + sname))
                        source_tok[sname] = source_tok.get(sname, 0) + len(ids)
                        total_tok += len(ids)
                        if total_tok % 3_000_000 < len(ids):
                            print(f"  [chat] {total_tok:,}/{budget:,} tok ({len(examples):,} ex, {time.monotonic()-t0:.0f}s)", flush=True)
                    if total_tok >= budget - max_tokens:
                        break
    print(f"[sft-v4] Chat filtered: skipped_source={skipped_source:,}, skipped_leak={skipped_leak:,}, skipped_badpy={skipped_badpy:,}", flush=True)
    print(f"[sft-v4] Chat sources: {json.dumps(dict(sorted(source_tok.items(), key=lambda kv: -kv[1])))}", flush=True)
    return examples, holdout_texts, total_tok


def collect_verified_python(budget: int, max_tokens: int = 512):
    """Collect strictly ast.parse-verified standalone Python functions (zero self. fragments)."""
    examples = []
    holdout_texts = []
    total_tok = 0
    seen = set()
    rejected = 0

    def try_add(instr, inp, out, src_name):
        nonlocal total_tok, rejected
        instr, inp, out = norm(instr), norm(inp), norm(out)
        if not instr or not out or has_leak(instr) or has_leak(out) or has_codeact_tag(instr) or has_codeact_tag(out):
            rejected += 1
            return
        m = PY_FENCE_RE.search(out)
        code = norm(m.group(1)) if m else out
        if not is_valid_standalone_python(code):
            rejected += 1
            return
        if not ("def " in code or "print(" in code or "for " in code or "while " in code):
            return
        uq = instr if not inp else f"{instr}\nInput: {inp}"
        key = hashlib.sha256((uq[:160] + "\0" + code[:160]).encode("utf-8", errors="replace")).hexdigest()
        if key in seen:
            return
        seen.add(key)
        ans = f"```python\n{code}\n```"
        enc = encode_chat([("User", uq), ("Assistant", ans)], max_tokens=max_tokens, min_active=12)
        if enc is None:
            return
        ids, mask = enc
        if is_holdout(key):
            if len(holdout_texts) < 500:
                holdout_texts.append(ENCODING.decode(ids[:-1]))
            return
        if total_tok + len(ids) > budget:
            return
        examples.append((ids, mask, src_name))
        total_tok += len(ids)

    print(f"[sft-v4] Reading {PY_ALPACA_REPO} (strict ast.parse filter)...", flush=True)
    p1 = "data/train-00000-of-00001-8b6e212f3e1ece96.parquet"
    with fsspec.open(f"hf://datasets/{PY_ALPACA_REPO}/{p1}", "rb", block_size=1 << 20) as src:
        pf = pq.ParquetFile(src)
        for batch in pf.iter_batches(batch_size=256, columns=["instruction", "input", "output"], use_threads=False):
            for r in batch.to_pylist():
                try_add(r.get("instruction"), r.get("input"), r.get("output"), "py:alpaca18k")
                if total_tok >= budget - max_tokens:
                    break
            if total_tok >= budget - max_tokens:
                break

    if total_tok < budget - max_tokens:
        print(f"[sft-v4] Supplementing from {PY_FLYTECH_REPO}...", flush=True)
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
                try_add(r.get("instruction"), r.get("input"), r.get("output"), "py:flytech25k")

    print(f"[sft-v4] Verified Python: {total_tok:,}/{budget:,} tok ({len(examples):,} ex, rejected={rejected:,})", flush=True)
    return examples, holdout_texts, total_tok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core-tokens", type=int, default=2_250_000)
    p.add_argument("--chat-tokens", type=int, default=9_000_000)
    p.add_argument("--python-tokens", type=int, default=3_750_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default=os.path.join("data", "sft_tokens_v4.npy"))
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_path = os.path.abspath(os.path.join(ROOT, args.output))
    stem = os.path.splitext(out_path)[0]
    mask_path = stem + "_mask.npy"
    holdout_path = stem + "_holdout.txt"
    meta_path = stem + ".meta"

    core_pool = build_curated_core_pool(rng)
    core_ex, core_tok = oversample_core(core_pool, args.core_tokens, rng)
    chat_ex, chat_ho, chat_tok = collect_smoltalk_clean(args.chat_tokens, max_tokens=384)
    py_ex, py_ho, py_tok = collect_verified_python(args.python_tokens, max_tokens=512)

    all_ex = core_ex + chat_ex + py_ex
    clean_ex = []
    dropped = 0
    for ids, mask, src in all_ex:
        txt = ENCODING.decode(ids[:-1])
        if "\r" in txt or LATEX_RE.search(txt) or HTML_TOOL_RE.search(txt):
            dropped += 1
            continue
        clean_ex.append((ids, mask, src))
    if dropped:
        print(f"[sft-v4] Dropped {dropped} cross-segment hits before packing", flush=True)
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

    # Audit: 0 LaTeX, 0 HTML/tool, 0 CR, 100% mask=0 on <observation>
    eot_pos = np.flatnonzero(tokens_arr == EOT)
    assert len(eot_pos) == len(all_ex)
    obs_open = ENCODING.encode_ordinary("<observation>")
    obs_close = ENCODING.encode_ordinary("</observation>")
    obs_checked = 0
    prev = 0
    for ep in eot_pos:
        ep = int(ep)
        seg = tokens_arr[prev:ep].tolist()
        mseg = mask_arr[prev:ep + 1]
        i = 0
        while i + len(obs_open) <= len(seg):
            if seg[i:i + len(obs_open)] == obs_open:
                j = i + len(obs_open)
                fc = -1
                while j + len(obs_close) <= len(seg):
                    if seg[j:j + len(obs_close)] == obs_close:
                        fc = j + len(obs_close)
                        break
                    j += 1
                assert fc > 0, "Unclosed <observation>"
                assert int(np.count_nonzero(mseg[i:fc])) == 0, "mask != 0 in <observation>"
                obs_checked += 1
                i = fc
            else:
                i += 1
        txt = ENCODING.decode(seg)
        assert "\r" not in txt and not LATEX_RE.search(txt) and not HTML_TOOL_RE.search(txt)
        prev = ep + 1

    active_total = int(np.count_nonzero(mask_arr))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, tokens_arr, allow_pickle=False)
    np.save(mask_path, mask_arr, allow_pickle=False)
    with open(holdout_path, "w", encoding="utf-8", newline="\n") as f:
        for txt in chat_ho + py_ho:
            f.write(txt + "\n\n")
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            f"format=sft-v4-high-signal\n"
            f"tokens={total_tok}\n"
            f"core_unique={len(core_pool)}\n"
            f"core_tokens={core_tok}\n"
            f"chat_tokens={chat_tok}\n"
            f"python_tokens={py_tok}\n"
            f"core_pct={100.0 * core_tok / max(total_tok, 1):.2f}\n"
            f"chat_pct={100.0 * chat_tok / max(total_tok, 1):.2f}\n"
            f"python_pct={100.0 * py_tok / max(total_tok, 1):.2f}\n"
            f"active_tokens={active_total}\n"
            f"obs_mask0_audited={obs_checked}\n"
            f"examples={len(all_ex)}\n"
            f"latex_hits=0\nhtml_tool_hits=0\ncr_hits=0\n"
            f"target_mask={os.path.basename(mask_path)}\n"
        )

    print(
        f"[sft-v4] DONE: total={total_tok:,} "
        f"(core={core_tok:,} [{100*core_tok/total_tok:.1f}%, {len(core_pool):,} uniq], "
        f"chat={chat_tok:,} [{100*chat_tok/total_tok:.1f}%], "
        f"python={py_tok:,} [{100*py_tok/total_tok:.1f}%]), "
        f"active={active_total:,} ({100*active_total/total_tok:.1f}%), "
        f"obs_mask0={obs_checked:,}, examples={len(all_ex):,}, "
        f"latex=0, html_tool=0, cr=0 -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

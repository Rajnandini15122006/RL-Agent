"""Generate and verify the curated multi-category coding benchmark splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.schema import CodingTask, check_split_leakage, load_all_splits  # noqa: E402


def _task(
    *,
    task_id: str,
    split: str,
    category: str,
    difficulty: str,
    title: str,
    prompt: str,
    input_spec: str,
    expected_interface: str,
    entrypoint: str,
    hidden_tests: list[str],
    reference_solution: str,
    starter_code: str = "",
    timeout_seconds: float = 5.0,
    memory_mb: int = 256,
    tags: list[str] | None = None,
) -> tuple[dict, str]:
    payload = {
        "task_id": task_id,
        "split": split,
        "category": category,
        "difficulty": difficulty,
        "title": title,
        "prompt": prompt,
        "input_spec": input_spec,
        "expected_interface": expected_interface,
        "entrypoint": entrypoint,
        "starter_code": starter_code,
        "hidden_tests": hidden_tests,
        "resource_limits": {
            "timeout_seconds": timeout_seconds,
            "memory_mb": memory_mb,
            "cpus": 1.0,
            "pids_limit": 32,
        },
        "deterministic": True,
        "tags": tags or [category, difficulty],
    }
    return payload, reference_solution


TASKS_WITH_SOLUTIONS = [
    # ======================= TRAIN SPLIT (20 tasks) =======================
    _task(
        task_id="tr_func_01",
        split="train",
        category="function_implementation",
        difficulty="easy",
        title="Run-Length Encode String",
        prompt="Implement run_length_encode(text) to compress consecutive identical characters into '<char><count>' pairs.",
        input_spec="text: str (arbitrary ASCII string, possibly empty)",
        expected_interface="def run_length_encode(text: str) -> str:",
        entrypoint="run_length_encode",
        hidden_tests=[
            "assert run_length_encode('') == ''",
            "assert run_length_encode('a') == 'a1'",
            "assert run_length_encode('aaabbc') == 'a3b2c1'",
            "assert run_length_encode('abba') == 'a1b2a1'",
        ],
        reference_solution=(
            "def run_length_encode(text: str) -> str:\n"
            "    if not text:\n"
            "        return ''\n"
            "    out = []\n"
            "    cur = text[0]\n"
            "    cnt = 1\n"
            "    for ch in text[1:]:\n"
            "        if ch == cur:\n"
            "            cnt += 1\n"
            "        else:\n"
            "            out.append(f'{cur}{cnt}')\n"
            "            cur = ch\n"
            "            cnt = 1\n"
            "    out.append(f'{cur}{cnt}')\n"
            "    return ''.join(out)\n"
        ),
    ),
    _task(
        task_id="tr_func_02",
        split="train",
        category="function_implementation",
        difficulty="easy",
        title="Flatten Nested Integer Lists",
        prompt="Implement flatten_ints(items) to recursively flatten arbitrarily nested lists of integers in left-to-right order.",
        input_spec="items: list containing ints or nested lists of ints",
        expected_interface="def flatten_ints(items: list) -> list[int]:",
        entrypoint="flatten_ints",
        hidden_tests=[
            "assert flatten_ints([]) == []",
            "assert flatten_ints([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]",
            "assert flatten_ints([[[]], [0]]) == [0]",
            "assert flatten_ints([-1, [-2, -3]]) == [-1, -2, -3]",
        ],
        reference_solution=(
            "def flatten_ints(items: list) -> list[int]:\n"
            "    res = []\n"
            "    for item in items:\n"
            "        if isinstance(item, list):\n"
            "            res.extend(flatten_ints(item))\n"
            "        else:\n"
            "            res.append(item)\n"
            "    return res\n"
        ),
    ),
    _task(
        task_id="tr_func_03",
        split="train",
        category="function_implementation",
        difficulty="medium",
        title="CamelCase to snake_case",
        prompt="Convert a camelCase or PascalCase identifier string into lowercase snake_case, handling consecutive uppercase acronyms.",
        input_spec="name: str (non-empty or empty identifier)",
        expected_interface="def to_snake_case(name: str) -> str:",
        entrypoint="to_snake_case",
        hidden_tests=[
            "assert to_snake_case('') == ''",
            "assert to_snake_case('camelCase') == 'camel_case'",
            "assert to_snake_case('HTTPServerError') == 'http_server_error'",
            "assert to_snake_case('userID2') == 'user_id2'",
        ],
        reference_solution=(
            "import re\n"
            "def to_snake_case(name: str) -> str:\n"
            "    if not name:\n"
            "        return ''\n"
            "    s1 = re.sub(r'(.)([A-Z][a-z]+)', r'\\1_\\2', name)\n"
            "    return re.sub(r'([a-z0-9])([A-Z])', r'\\1_\\2', s1).lower()\n"
        ),
    ),
    _task(
        task_id="tr_func_04",
        split="train",
        category="function_implementation",
        difficulty="medium",
        title="Chunk Sequence Evenly",
        prompt="Split a list into contiguous chunks of size k (the final chunk may be shorter). Raise ValueError if k <= 0.",
        input_spec="seq: list, k: int",
        expected_interface="def chunk_list(seq: list, k: int) -> list[list]:",
        entrypoint="chunk_list",
        hidden_tests=[
            "assert chunk_list([], 3) == []",
            "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
            "assert chunk_list([1, 2], 5) == [[1, 2]]",
            "try:\n    chunk_list([1], 0)\n    assert False\nexcept ValueError:\n    pass",
        ],
        reference_solution=(
            "def chunk_list(seq: list, k: int) -> list[list]:\n"
            "    if k <= 0:\n"
            "        raise ValueError('k must be positive')\n"
            "    return [seq[i:i + k] for i in range(0, len(seq), k)]\n"
        ),
    ),
    _task(
        task_id="tr_debug_01",
        split="train",
        category="debugging",
        difficulty="easy",
        title="Fix Binary Search Off-by-One",
        prompt="Fix the buggy binary_search implementation so it returns the index of target in a sorted list or -1 if absent.",
        input_spec="nums: sorted list[int], target: int",
        expected_interface="def binary_search(nums: list[int], target: int) -> int:",
        entrypoint="binary_search",
        starter_code=(
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid\n"
            "    return -1\n"
        ),
        hidden_tests=[
            "assert binary_search([], 5) == -1",
            "assert binary_search([1, 3, 5, 7], 7) == 3",
            "assert binary_search([1, 3, 5, 7], 1) == 0",
            "assert binary_search([1, 3, 5, 7], 4) == -1",
        ],
        reference_solution=(
            "def binary_search(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
    ),
    _task(
        task_id="tr_debug_02",
        split="train",
        category="debugging",
        difficulty="easy",
        title="Fix Mutable Default Cache Bug",
        prompt="Fix append_unique so repeated calls without an explicit seen list do not leak state across calls.",
        input_spec="value: int, seen: list[int] | None = None",
        expected_interface="def append_unique(value: int, seen: list[int] | None = None) -> list[int]:",
        entrypoint="append_unique",
        starter_code=(
            "def append_unique(value: int, seen: list[int] = []) -> list[int]:\n"
            "    if value not in seen:\n"
            "        seen.append(value)\n"
            "    return seen\n"
        ),
        hidden_tests=[
            "assert append_unique(1) == [1]",
            "assert append_unique(2) == [2]",
            "assert append_unique(2, [1, 2]) == [1, 2]",
            "assert append_unique(3, [1, 2]) == [1, 2, 3]",
        ],
        reference_solution=(
            "def append_unique(value: int, seen: list[int] | None = None) -> list[int]:\n"
            "    if seen is None:\n"
            "        seen = []\n"
            "    if value not in seen:\n"
            "        seen.append(value)\n"
            "    return seen\n"
        ),
    ),
    _task(
        task_id="tr_debug_03",
        split="train",
        category="debugging",
        difficulty="medium",
        title="Fix Moving Average Window",
        prompt="Fix moving_average(values, window) so it computes exact sliding averages for every full window without skipping the final element or crashing on empty input.",
        input_spec="values: list[float], window: int > 0",
        expected_interface="def moving_average(values: list[float], window: int) -> list[float]:",
        entrypoint="moving_average",
        starter_code=(
            "def moving_average(values: list[float], window: int) -> list[float]:\n"
            "    out = []\n"
            "    for i in range(len(values) - window):\n"
            "        out.append(sum(values[i:i+window]) / window)\n"
            "    return out\n"
        ),
        hidden_tests=[
            "assert moving_average([], 3) == []",
            "assert moving_average([1.0, 2.0], 3) == []",
            "assert moving_average([2.0, 4.0, 6.0, 8.0], 2) == [3.0, 5.0, 7.0]",
            "assert moving_average([10.0], 1) == [10.0]",
        ],
        reference_solution=(
            "def moving_average(values: list[float], window: int) -> list[float]:\n"
            "    if window <= 0:\n"
            "        raise ValueError('window must be positive')\n"
            "    if len(values) < window:\n"
            "        return []\n"
            "    cur = sum(values[:window])\n"
            "    out = [cur / window]\n"
            "    for i in range(window, len(values)):\n"
            "        cur += values[i] - values[i - window]\n"
            "        out.append(cur / window)\n"
            "    return out\n"
        ),
    ),
    _task(
        task_id="tr_debug_04",
        split="train",
        category="debugging",
        difficulty="medium",
        title="Fix Balanced Brackets Checker",
        prompt="Fix is_balanced(expr) so mismatched closing brackets, stray closers, and unclosed openers all return False.",
        input_spec="expr: str containing (), [], {} and optional other chars",
        expected_interface="def is_balanced(expr: str) -> bool:",
        entrypoint="is_balanced",
        starter_code=(
            "def is_balanced(expr: str) -> bool:\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack = []\n"
            "    for ch in expr:\n"
            "        if ch in '([{':\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if stack[-1] != pairs[ch]:\n"
            "                return False\n"
            "            stack.pop()\n"
            "    return True\n"
        ),
        hidden_tests=[
            "assert is_balanced('') is True",
            "assert is_balanced('([{}])') is True",
            "assert is_balanced(')') is False",
            "assert is_balanced('(()') is False",
            "assert is_balanced('([)]') is False",
        ],
        reference_solution=(
            "def is_balanced(expr: str) -> bool:\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack = []\n"
            "    for ch in expr:\n"
            "        if ch in '([{':\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack[-1] != pairs[ch]:\n"
            "                return False\n"
            "            stack.pop()\n"
            "    return len(stack) == 0\n"
        ),
    ),
    _task(
        task_id="tr_algo_01",
        split="train",
        category="algorithmic",
        difficulty="easy",
        title="Two Sum Indices",
        prompt="Return sorted indices (i, j) with i < j such that nums[i] + nums[j] == target, or None if no pair exists.",
        input_spec="nums: list[int], target: int",
        expected_interface="def two_sum_indices(nums: list[int], target: int) -> tuple[int, int] | None:",
        entrypoint="two_sum_indices",
        hidden_tests=[
            "assert two_sum_indices([2, 7, 11, 15], 9) == (0, 1)",
            "assert two_sum_indices([3, 3], 6) == (0, 1)",
            "assert two_sum_indices([1, 2, 3], 7) is None",
            "assert two_sum_indices([], 0) is None",
        ],
        reference_solution=(
            "def two_sum_indices(nums: list[int], target: int) -> tuple[int, int] | None:\n"
            "    seen = {}\n"
            "    for idx, val in enumerate(nums):\n"
            "        need = target - val\n"
            "        if need in seen:\n"
            "            return (seen[need], idx)\n"
            "        if val not in seen:\n"
            "            seen[val] = idx\n"
            "    return None\n"
        ),
    ),
    _task(
        task_id="tr_algo_02",
        split="train",
        category="algorithmic",
        difficulty="medium",
        title="Maximum Subarray Sum (Kadane)",
        prompt="Compute the maximum contiguous non-empty subarray sum. Raise ValueError on an empty list.",
        input_spec="nums: list[int]",
        expected_interface="def max_subarray_sum(nums: list[int]) -> int:",
        entrypoint="max_subarray_sum",
        hidden_tests=[
            "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6",
            "assert max_subarray_sum([-5, -1, -9]) == -1",
            "assert max_subarray_sum([7]) == 7",
            "try:\n    max_subarray_sum([])\n    assert False\nexcept ValueError:\n    pass",
        ],
        reference_solution=(
            "def max_subarray_sum(nums: list[int]) -> int:\n"
            "    if not nums:\n"
            "        raise ValueError('empty input')\n"
            "    cur = best = nums[0]\n"
            "    for x in nums[1:]:\n"
            "        cur = max(x, cur + x)\n"
            "        best = max(best, cur)\n"
            "    return best\n"
        ),
    ),
    _task(
        task_id="tr_algo_03",
        split="train",
        category="algorithmic",
        difficulty="medium",
        title="Longest Unique Substring Length",
        prompt="Return the length of the longest substring without repeating characters.",
        input_spec="s: str",
        expected_interface="def length_of_longest_unique(s: str) -> int:",
        entrypoint="length_of_longest_unique",
        hidden_tests=[
            "assert length_of_longest_unique('') == 0",
            "assert length_of_longest_unique('abcabcbb') == 3",
            "assert length_of_longest_unique('bbbbb') == 1",
            "assert length_of_longest_unique('pwwkew') == 3",
        ],
        reference_solution=(
            "def length_of_longest_unique(s: str) -> int:\n"
            "    last = {}\n"
            "    start = 0\n"
            "    best = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        if ch in last and last[ch] >= start:\n"
            "            start = last[ch] + 1\n"
            "        last[ch] = i\n"
            "        best = max(best, i - start + 1)\n"
            "    return best\n"
        ),
    ),
    _task(
        task_id="tr_algo_04",
        split="train",
        category="algorithmic",
        difficulty="hard",
        title="Minimum Coin Change",
        prompt="Given positive coin denominations and target amount >= 0, return the minimum number of coins to make amount, or -1 if impossible.",
        input_spec="coins: list[int], amount: int",
        expected_interface="def min_coin_change(coins: list[int], amount: int) -> int:",
        entrypoint="min_coin_change",
        hidden_tests=[
            "assert min_coin_change([1, 2, 5], 11) == 3",
            "assert min_coin_change([2], 3) == -1",
            "assert min_coin_change([1, 5], 0) == 0",
            "assert min_coin_change([3, 4], 6) == 2",
        ],
        reference_solution=(
            "def min_coin_change(coins: list[int], amount: int) -> int:\n"
            "    if amount == 0:\n"
            "        return 0\n"
            "    inf = amount + 1\n"
            "    dp = [0] + [inf] * amount\n"
            "    for c in coins:\n"
            "        if c <= 0:\n"
            "            continue\n"
            "        for x in range(c, amount + 1):\n"
            "            if dp[x - c] + 1 < dp[x]:\n"
            "                dp[x] = dp[x - c] + 1\n"
            "    return -1 if dp[amount] == inf else dp[amount]\n"
        ),
    ),
    _task(
        task_id="tr_data_01",
        split="train",
        category="data_processing",
        difficulty="easy",
        title="Group Records by Key",
        prompt="Group a list of dictionaries by record[key], preserving relative order within each group. Skip records missing the key.",
        input_spec="records: list[dict], key: str",
        expected_interface="def group_by_key(records: list[dict], key: str) -> dict:",
        entrypoint="group_by_key",
        hidden_tests=[
            "assert group_by_key([], 'k') == {}",
            "assert group_by_key([{'k': 'a', 'v': 1}, {'v': 2}, {'k': 'a', 'v': 3}, {'k': 'b', 'v': 4}], 'k') == {'a': [{'k': 'a', 'v': 1}, {'k': 'a', 'v': 3}], 'b': [{'k': 'b', 'v': 4}]}",
        ],
        reference_solution=(
            "def group_by_key(records: list[dict], key: str) -> dict:\n"
            "    groups = {}\n"
            "    for rec in records:\n"
            "        if key in rec:\n"
            "            groups.setdefault(rec[key], []).append(rec)\n"
            "    return groups\n"
        ),
    ),
    _task(
        task_id="tr_data_02",
        split="train",
        category="data_processing",
        difficulty="medium",
        title="Aggregate Event Counts Per User",
        prompt="Given log lines 'timestamp,user_id,action', count total actions per user_id ignoring blank or malformed lines (< 3 comma fields).",
        input_spec="lines: list[str]",
        expected_interface="def count_user_actions(lines: list[str]) -> dict[str, int]:",
        entrypoint="count_user_actions",
        hidden_tests=[
            "assert count_user_actions([]) == {}",
            "assert count_user_actions(['10,u1,click', '', 'badline', '11,u1,view', '12,u2,click']) == {'u1': 2, 'u2': 1}",
            "assert count_user_actions(['10, ,click']) == {}",
        ],
        reference_solution=(
            "def count_user_actions(lines: list[str]) -> dict[str, int]:\n"
            "    counts = {}\n"
            "    for raw in lines:\n"
            "        parts = [p.strip() for p in raw.split(',')]\n"
            "        if len(parts) != 3 or not parts[1] or not parts[2]:\n"
            "            continue\n"
            "        uid = parts[1]\n"
            "        counts[uid] = counts.get(uid, 0) + 1\n"
            "    return counts\n"
        ),
    ),
    _task(
        task_id="tr_data_03",
        split="train",
        category="data_processing",
        difficulty="medium",
        title="Normalize and Deduplicate Emails",
        prompt="Lowercase, strip whitespace, drop invalid emails without exactly one '@' and a '.' in the domain, and return sorted unique addresses.",
        input_spec="emails: list[str]",
        expected_interface="def clean_emails(emails: list[str]) -> list[str]:",
        entrypoint="clean_emails",
        hidden_tests=[
            "assert clean_emails([]) == []",
            "assert clean_emails([' Alice@Example.COM ', 'alice@example.com', 'bad@nodot', 'a@b@c.com', 'bob@site.org']) == ['alice@example.com', 'bob@site.org']",
            "assert clean_emails(['@domain.com', 'user@']) == []",
        ],
        reference_solution=(
            "def clean_emails(emails: list[str]) -> list[str]:\n"
            "    valid = set()\n"
            "    for e in emails:\n"
            "        s = e.strip().lower()\n"
            "        if s.count('@') != 1:\n"
            "            continue\n"
            "        local, dom = s.split('@')\n"
            "        if local and '.' in dom and not dom.startswith('.') and not dom.endswith('.'):\n"
            "            valid.add(s)\n"
            "    return sorted(valid)\n"
        ),
    ),
    _task(
        task_id="tr_data_04",
        split="train",
        category="data_processing",
        difficulty="hard",
        title="Top-K Frequent Words",
        prompt="Return the top k most frequent lowercase alphanumeric words from text; break ties alphabetically.",
        input_spec="text: str, k: int",
        expected_interface="def top_k_words(text: str, k: int) -> list[str]:",
        entrypoint="top_k_words",
        hidden_tests=[
            "assert top_k_words('', 3) == []",
            "assert top_k_words('hello world hello', 0) == []",
            "assert top_k_words('Banana apple banana Apple cherry banana', 2) == ['banana', 'apple']",
            "assert top_k_words('cat dog bird', 2) == ['bird', 'cat']",
        ],
        reference_solution=(
            "import re\n"
            "from collections import Counter\n"
            "def top_k_words(text: str, k: int) -> list[str]:\n"
            "    if k <= 0 or not text:\n"
            "        return []\n"
            "    words = re.findall(r'[a-z0-9]+', text.lower())\n"
            "    counts = Counter(words)\n"
            "    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            "    return [w for w, _ in ordered[:k]]\n"
        ),
    ),
    _task(
        task_id="tr_edge_01",
        split="train",
        category="edge_case",
        difficulty="easy",
        title="Safe Integer Division",
        prompt="Perform integer floor division a // b, returning default if b == 0.",
        input_spec="a: int, b: int, default: int | None = None",
        expected_interface="def safe_div(a: int, b: int, default: int | None = None) -> int | None:",
        entrypoint="safe_div",
        hidden_tests=[
            "assert safe_div(10, 2) == 5",
            "assert safe_div(10, 0) is None",
            "assert safe_div(10, 0, -1) == -1",
            "assert safe_div(-7, 2) == -4",
        ],
        reference_solution=(
            "def safe_div(a: int, b: int, default: int | None = None) -> int | None:\n"
            "    if b == 0:\n"
            "        return default\n"
            "    return a // b\n"
        ),
    ),
    _task(
        task_id="tr_edge_02",
        split="train",
        category="edge_case",
        difficulty="medium",
        title="Deep Dictionary Lookup",
        prompt="Retrieve a nested value from mapping using dot-separated path, returning default if any segment is missing or non-mapping.",
        input_spec="data: dict, path: str, default: object = None",
        expected_interface="def deep_get(data: dict, path: str, default: object = None) -> object:",
        entrypoint="deep_get",
        hidden_tests=[
            "assert deep_get({'a': {'b': 3}}, 'a.b') == 3",
            "assert deep_get({'a': 5}, 'a.b', 'missing') == 'missing'",
            "assert deep_get({'a': None}, 'a', 'missing') is None",
            "assert deep_get({'a': 1}, '', 'missing') == 'missing'",
        ],
        reference_solution=(
            "def deep_get(data: dict, path: str, default: object = None) -> object:\n"
            "    if not path:\n"
            "        return default\n"
            "    cur = data\n"
            "    for part in path.split('.'):\n"
            "        if not isinstance(cur, dict) or part not in cur:\n"
            "            return default\n"
            "        cur = cur[part]\n"
            "    return cur\n"
        ),
    ),
    _task(
        task_id="tr_edge_03",
        split="train",
        category="edge_case",
        difficulty="medium",
        title="Compare Semantic Versions",
        prompt="Compare two dotted version strings (e.g. '1.2' vs '1.2.0'). Return -1 if v1 < v2, 0 if equal, 1 if v1 > v2.",
        input_spec="v1: str, v2: str (non-negative integer components)",
        expected_interface="def compare_versions(v1: str, v2: str) -> int:",
        entrypoint="compare_versions",
        hidden_tests=[
            "assert compare_versions('1.2', '1.2.0') == 0",
            "assert compare_versions('1.01', '1.1') == 0",
            "assert compare_versions('1.10', '1.2') == 1",
            "assert compare_versions('0.9.9', '1.0') == -1",
        ],
        reference_solution=(
            "def compare_versions(v1: str, v2: str) -> int:\n"
            "    p1 = [int(x) for x in v1.split('.')] if v1 else []\n"
            "    p2 = [int(x) for x in v2.split('.')] if v2 else []\n"
            "    n = max(len(p1), len(p2))\n"
            "    p1.extend([0] * (n - len(p1)))\n"
            "    p2.extend([0] * (n - len(p2)))\n"
            "    if p1 < p2:\n"
            "        return -1\n"
            "    if p1 > p2:\n"
            "        return 1\n"
            "    return 0\n"
        ),
    ),
    _task(
        task_id="tr_edge_04",
        split="train",
        category="edge_case",
        difficulty="hard",
        title="Parse Bounded Integer List",
        prompt="Parse comma-separated integers with optional whitespace, rejecting empty strings, floats, or values outside [lo, hi] by raising ValueError.",
        input_spec="raw: str, lo: int, hi: int",
        expected_interface="def parse_bounded_ints(raw: str, lo: int, hi: int) -> list[int]:",
        entrypoint="parse_bounded_ints",
        hidden_tests=[
            "assert parse_bounded_ints('', 0, 10) == []",
            "assert parse_bounded_ints(' 1, -2 , 10 ', -5, 10) == [1, -2, 10]",
            "for bad in ['1, 11', '1, 2.5', '1,,2']:\n    try:\n        parse_bounded_ints(bad, 0, 10)\n        assert False\n    except ValueError:\n        pass",
        ],
        reference_solution=(
            "def parse_bounded_ints(raw: str, lo: int, hi: int) -> list[int]:\n"
            "    if not raw.strip():\n"
            "        return []\n"
            "    out = []\n"
            "    for tok in raw.split(','):\n"
            "        s = tok.strip()\n"
            "        if not s:\n"
            "            raise ValueError('empty item')\n"
            "        val = int(s)\n"
            "        if val < lo or val > hi:\n"
            "            raise ValueError('out of bounds')\n"
            "        out.append(val)\n"
            "    return out\n"
        ),
    ),

    # ======================= VALIDATION SPLIT (8 tasks) =======================
    _task(
        task_id="val_func_01",
        split="val",
        category="function_implementation",
        difficulty="easy",
        title="Matrix Transpose",
        prompt="Return the transpose of a rectangular 2D list of integers; return [] for empty input.",
        input_spec="matrix: list[list[int]]",
        expected_interface="def transpose_matrix(matrix: list[list[int]]) -> list[list[int]]:",
        entrypoint="transpose_matrix",
        hidden_tests=[
            "assert transpose_matrix([]) == []",
            "assert transpose_matrix([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]",
            "assert transpose_matrix([[9]]) == [[9]]",
        ],
        reference_solution=(
            "def transpose_matrix(matrix: list[list[int]]) -> list[list[int]]:\n"
            "    if not matrix or not matrix[0]:\n"
            "        return []\n"
            "    return [[row[c] for row in matrix] for c in range(len(matrix[0]))]\n"
        ),
    ),
    _task(
        task_id="val_func_02",
        split="val",
        category="function_implementation",
        difficulty="medium",
        title="Run-Length Decode String",
        prompt="Decode an encoded string of '<char><positive_int>' runs back to the original string.",
        input_spec="encoded: str",
        expected_interface="def run_length_decode(encoded: str) -> str:",
        entrypoint="run_length_decode",
        hidden_tests=[
            "assert run_length_decode('') == ''",
            "assert run_length_decode('a3b2c1') == 'aaabbc'",
            "assert run_length_decode('x12y1') == 'x' * 12 + 'y'",
        ],
        reference_solution=(
            "def run_length_decode(encoded: str) -> str:\n"
            "    out = []\n"
            "    i = 0\n"
            "    n = len(encoded)\n"
            "    while i < n:\n"
            "        ch = encoded[i]\n"
            "        i += 1\n"
            "        j = i\n"
            "        while j < n and encoded[j].isdigit():\n"
            "            j += 1\n"
            "        out.append(ch * int(encoded[i:j]))\n"
            "        i = j\n"
            "    return ''.join(out)\n"
        ),
    ),
    _task(
        task_id="val_debug_01",
        split="val",
        category="debugging",
        difficulty="medium",
        title="Fix Deduplicate Preserving Order",
        prompt="Fix dedupe_ordered so it removes duplicates while preserving the exact first-seen order without mutating the input list.",
        input_spec="items: list[int]",
        expected_interface="def dedupe_ordered(items: list[int]) -> list[int]:",
        entrypoint="dedupe_ordered",
        starter_code=(
            "def dedupe_ordered(items: list[int]) -> list[int]:\n"
            "    return list(set(items))\n"
        ),
        hidden_tests=[
            "assert dedupe_ordered([]) == []",
            "assert dedupe_ordered([3, 1, 2, 1, 3, 4]) == [3, 1, 2, 4]",
            "src = [2, 2, 1]; assert dedupe_ordered(src) == [2, 1] and src == [2, 2, 1]",
        ],
        reference_solution=(
            "def dedupe_ordered(items: list[int]) -> list[int]:\n"
            "    seen = set()\n"
            "    out = []\n"
            "    for x in items:\n"
            "        if x not in seen:\n"
            "            seen.add(x)\n"
            "            out.append(x)\n"
            "    return out\n"
        ),
    ),
    _task(
        task_id="val_debug_02",
        split="val",
        category="debugging",
        difficulty="hard",
        title="Fix LRU Cache Capacity Eviction",
        prompt="Fix LRUCacheWrapper.process_ops(capacity, ops) where ops are ('get', k) or ('put', k, v). Get updates recency and returns value or -1; put inserts/updates and evicts least recently used.",
        input_spec="capacity: int > 0, ops: list[tuple]",
        expected_interface="def run_lru_ops(capacity: int, ops: list[tuple]) -> list[int]:",
        entrypoint="run_lru_ops",
        starter_code=(
            "def run_lru_ops(capacity: int, ops: list[tuple]) -> list[int]:\n"
            "    cache = {}\n"
            "    results = []\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            results.append(cache.get(op[1], -1))\n"
            "        else:\n"
            "            if len(cache) >= capacity:\n"
            "                cache.pop(next(iter(cache)))\n"
            "            cache[op[1]] = op[2]\n"
            "    return results\n"
        ),
        hidden_tests=[
            "assert run_lru_ops(2, [('put', 1, 10), ('put', 2, 20), ('get', 1), ('put', 3, 30), ('get', 2), ('get', 3)]) == [10, -1, 30]",
            "assert run_lru_ops(1, [('put', 1, 5), ('put', 1, 9), ('get', 1)]) == [9]",
        ],
        reference_solution=(
            "from collections import OrderedDict\n"
            "def run_lru_ops(capacity: int, ops: list[tuple]) -> list[int]:\n"
            "    cache = OrderedDict()\n"
            "    results = []\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            k = op[1]\n"
            "            if k in cache:\n"
            "                cache.move_to_end(k)\n"
            "                results.append(cache[k])\n"
            "            else:\n"
            "                results.append(-1)\n"
            "        else:\n"
            "            k, v = op[1], op[2]\n"
            "            if k in cache:\n"
            "                cache.move_to_end(k)\n"
            "            cache[k] = v\n"
            "            if len(cache) > capacity:\n"
            "                cache.popitem(last=False)\n"
            "    return results\n"
        ),
    ),
    _task(
        task_id="val_algo_01",
        split="val",
        category="algorithmic",
        difficulty="medium",
        title="Merge Overlapping Intervals",
        prompt="Given closed intervals [start, end], merge all overlapping intervals and return them sorted by start.",
        input_spec="intervals: list[tuple[int, int]]",
        expected_interface="def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:",
        entrypoint="merge_intervals",
        hidden_tests=[
            "assert merge_intervals([]) == []",
            "assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]",
            "assert merge_intervals([(5, 7), (1, 5)]) == [(1, 7)]",
        ],
        reference_solution=(
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals)\n"
            "    merged = [ordered[0]]\n"
            "    for s, e in ordered[1:]:\n"
            "        ps, pe = merged[-1]\n"
            "        if s <= pe:\n"
            "            merged[-1] = (ps, max(pe, e))\n"
            "        else:\n"
            "            merged.append((s, e))\n"
            "    return merged\n"
        ),
    ),
    _task(
        task_id="val_algo_02",
        split="val",
        category="algorithmic",
        difficulty="hard",
        title="Topological Sort Kahn",
        prompt="Given n nodes 0..n-1 and directed edges (u, v) meaning u precedes v, return a valid topological ordering (breaking ties by smallest node index), or [] if a cycle exists.",
        input_spec="n: int, edges: list[tuple[int, int]]",
        expected_interface="def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:",
        entrypoint="topo_sort",
        hidden_tests=[
            "assert topo_sort(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [0, 1, 2, 3]",
            "assert topo_sort(2, [(0, 1), (1, 0)]) == []",
            "assert topo_sort(0, []) == []",
        ],
        reference_solution=(
            "import heapq\n"
            "def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    pq = [i for i in range(n) if indeg[i] == 0]\n"
            "    heapq.heapify(pq)\n"
            "    order = []\n"
            "    while pq:\n"
            "        u = heapq.heappop(pq)\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(pq, v)\n"
            "    return order if len(order) == n else []\n"
        ),
    ),
    _task(
        task_id="val_data_01",
        split="val",
        category="data_processing",
        difficulty="easy",
        title="Compute Median Without Statistics Module Ambiguity",
        prompt="Return the exact median of a non-empty list of numbers as float; raise ValueError if empty.",
        input_spec="nums: list[float]",
        expected_interface="def compute_median(nums: list[float]) -> float:",
        entrypoint="compute_median",
        hidden_tests=[
            "assert compute_median([3, 1, 2]) == 2.0",
            "assert compute_median([1, 2, 3, 4]) == 2.5",
            "try:\n    compute_median([])\n    assert False\nexcept ValueError:\n    pass",
        ],
        reference_solution=(
            "def compute_median(nums: list[float]) -> float:\n"
            "    if not nums:\n"
            "        raise ValueError('empty list')\n"
            "    s = sorted(nums)\n"
            "    m = len(s) // 2\n"
            "    if len(s) % 2 == 1:\n"
            "        return float(s[m])\n"
            "    return (s[m - 1] + s[m]) / 2.0\n"
        ),
    ),
    _task(
        task_id="val_edge_01",
        split="val",
        category="edge_case",
        difficulty="medium",
        title="Clamp and Round Percentage",
        prompt="Compute round(100 * num / den, 2) clamped to [0.0, 100.0]; return 0.0 when den <= 0.",
        input_spec="num: float, den: float",
        expected_interface="def safe_percent(num: float, den: float) -> float:",
        entrypoint="safe_percent",
        hidden_tests=[
            "assert safe_percent(1, 3) == 33.33",
            "assert safe_percent(5, 0) == 0.0",
            "assert safe_percent(-2, 10) == 0.0",
            "assert safe_percent(15, 10) == 100.0",
        ],
        reference_solution=(
            "def safe_percent(num: float, den: float) -> float:\n"
            "    if den <= 0:\n"
            "        return 0.0\n"
            "    pct = 100.0 * num / den\n"
            "    pct = max(0.0, min(100.0, pct))\n"
            "    return round(pct, 2)\n"
        ),
    ),

    # ======================= HELD-OUT TEST SPLIT (12 tasks) =======================
    _task(
        task_id="te_func_01",
        split="test",
        category="function_implementation",
        difficulty="easy",
        title="Caesar Cipher Shift",
        prompt="Shift ASCII letters in text forward by k positions preserving case and leaving non-letters unchanged.",
        input_spec="text: str, k: int",
        expected_interface="def caesar_shift(text: str, k: int) -> str:",
        entrypoint="caesar_shift",
        hidden_tests=[
            "assert caesar_shift('', 5) == ''",
            "assert caesar_shift('Abc-Z!', 2) == 'Cde-B!'",
            "assert caesar_shift('xyz', -3) == 'uvw'",
        ],
        reference_solution=(
            "def caesar_shift(text: str, k: int) -> str:\n"
            "    out = []\n"
            "    shift = k % 26\n"
            "    for ch in text:\n"
            "        if 'a' <= ch <= 'z':\n"
            "            out.append(chr((ord(ch) - ord('a') + shift) % 26 + ord('a')))\n"
            "        elif 'A' <= ch <= 'Z':\n"
            "            out.append(chr((ord(ch) - ord('A') + shift) % 26 + ord('A')))\n"
            "        else:\n"
            "            out.append(ch)\n"
            "    return ''.join(out)\n"
        ),
    ),
    _task(
        task_id="te_func_02",
        split="test",
        category="function_implementation",
        difficulty="medium",
        title="Spiral Matrix Traversal",
        prompt="Return all elements of a 2D matrix in clockwise spiral order.",
        input_spec="matrix: list[list[int]]",
        expected_interface="def spiral_order(matrix: list[list[int]]) -> list[int]:",
        entrypoint="spiral_order",
        hidden_tests=[
            "assert spiral_order([]) == []",
            "assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]",
            "assert spiral_order([[1, 2], [3, 4], [5, 6]]) == [1, 2, 4, 6, 5, 3]",
        ],
        reference_solution=(
            "def spiral_order(matrix: list[list[int]]) -> list[int]:\n"
            "    if not matrix or not matrix[0]:\n"
            "        return []\n"
            "    top, bottom = 0, len(matrix) - 1\n"
            "    left, right = 0, len(matrix[0]) - 1\n"
            "    res = []\n"
            "    while top <= bottom and left <= right:\n"
            "        for c in range(left, right + 1):\n"
            "            res.append(matrix[top][c])\n"
            "        top += 1\n"
            "        for r in range(top, bottom + 1):\n"
            "            res.append(matrix[r][right])\n"
            "        right -= 1\n"
            "        if top <= bottom:\n"
            "            for c in range(right, left - 1, -1):\n"
            "                res.append(matrix[bottom][c])\n"
            "            bottom -= 1\n"
            "        if left <= right:\n"
            "            for r in range(bottom, top - 1, -1):\n"
            "                res.append(matrix[r][left])\n"
            "            left += 1\n"
            "    return res\n"
        ),
    ),
    _task(
        task_id="te_func_03",
        split="test",
        category="function_implementation",
        difficulty="hard",
        title="Wildcard Pattern Match",
        prompt="Implement wildcard matching supporting '?' (matches any single character) and '*' (matches any sequence of characters including empty) over the full string.",
        input_spec="text: str, pattern: str",
        expected_interface="def wildcard_match(text: str, pattern: str) -> bool:",
        entrypoint="wildcard_match",
        hidden_tests=[
            "assert wildcard_match('', '*') is True",
            "assert wildcard_match('adceb', '*a*b') is True",
            "assert wildcard_match('acdcb', 'a*c?b') is False",
            "assert wildcard_match('abc', 'a?c') is True",
        ],
        reference_solution=(
            "def wildcard_match(text: str, pattern: str) -> bool:\n"
            "    i = j = 0\n"
            "    star = -1\n"
            "    match = 0\n"
            "    while i < len(text):\n"
            "        if j < len(pattern) and (pattern[j] == '?' or pattern[j] == text[i]):\n"
            "            i += 1\n"
            "            j += 1\n"
            "        elif j < len(pattern) and pattern[j] == '*':\n"
            "            star = j\n"
            "            match = i\n"
            "            j += 1\n"
            "        elif star != -1:\n"
            "            j = star + 1\n"
            "            match += 1\n"
            "            i = match\n"
            "        else:\n"
            "            return False\n"
            "    while j < len(pattern) and pattern[j] == '*':\n"
            "        j += 1\n"
            "    return j == len(pattern)\n"
        ),
    ),
    _task(
        task_id="te_debug_01",
        split="test",
        category="debugging",
        difficulty="easy",
        title="Fix Prime Number Detector",
        prompt="Fix is_prime(n) so negative numbers, 0, 1, 2, and composite squares like 9 or 49 are handled accurately.",
        input_spec="n: int",
        expected_interface="def is_prime(n: int) -> bool:",
        entrypoint="is_prime",
        starter_code=(
            "def is_prime(n: int) -> bool:\n"
            "    for d in range(2, int(n ** 0.5)):\n"
            "        if n % d == 0:\n"
            "            return False\n"
            "    return True\n"
        ),
        hidden_tests=[
            "assert is_prime(-7) is False",
            "assert is_prime(1) is False",
            "assert is_prime(2) is True",
            "assert is_prime(49) is False",
            "assert is_prime(97) is True",
        ],
        reference_solution=(
            "def is_prime(n: int) -> bool:\n"
            "    if n < 2:\n"
            "        return False\n"
            "    if n == 2:\n"
            "        return True\n"
            "    if n % 2 == 0:\n"
            "        return False\n"
            "    d = 3\n"
            "    while d * d <= n:\n"
            "        if n % d == 0:\n"
            "            return False\n"
            "        d += 2\n"
            "    return True\n"
        ),
    ),
    _task(
        task_id="te_debug_02",
        split="test",
        category="debugging",
        difficulty="medium",
        title="Fix Rotate Array In-Place",
        prompt="Fix rotate_right(nums, k) so it returns a new list rotated right by k steps, handling k >= len(nums) and empty lists.",
        input_spec="nums: list[int], k: int >= 0",
        expected_interface="def rotate_right(nums: list[int], k: int) -> list[int]:",
        entrypoint="rotate_right",
        starter_code=(
            "def rotate_right(nums: list[int], k: int) -> list[int]:\n"
            "    return nums[-k:] + nums[:-k]\n"
        ),
        hidden_tests=[
            "assert rotate_right([], 3) == []",
            "assert rotate_right([1, 2, 3, 4], 0) == [1, 2, 3, 4]",
            "assert rotate_right([1, 2, 3], 5) == [2, 3, 1]",
            "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]",
        ],
        reference_solution=(
            "def rotate_right(nums: list[int], k: int) -> list[int]:\n"
            "    if not nums:\n"
            "        return []\n"
            "    shift = k % len(nums)\n"
            "    if shift == 0:\n"
            "        return list(nums)\n"
            "    return nums[-shift:] + nums[:-shift]\n"
        ),
    ),
    _task(
        task_id="te_algo_01",
        split="test",
        category="algorithmic",
        difficulty="medium",
        title="Group Anagrams",
        prompt="Group words that are anagrams of each other; sort words inside each group and sort groups by their first word.",
        input_spec="words: list[str]",
        expected_interface="def group_anagrams(words: list[str]) -> list[list[str]]:",
        entrypoint="group_anagrams",
        hidden_tests=[
            "assert group_anagrams([]) == []",
            "assert group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]",
        ],
        reference_solution=(
            "from collections import defaultdict\n"
            "def group_anagrams(words: list[str]) -> list[list[str]]:\n"
            "    buckets = defaultdict(list)\n"
            "    for w in words:\n"
            "        buckets[''.join(sorted(w))].append(w)\n"
            "    groups = [sorted(g) for g in buckets.values()]\n"
            "    groups.sort(key=lambda g: g[0])\n"
            "    return groups\n"
        ),
    ),
    _task(
        task_id="te_algo_02",
        split="test",
        category="algorithmic",
        difficulty="hard",
        title="Edit Distance (Levenshtein)",
        prompt="Compute minimum single-character insertions, deletions, or substitutions required to transform word1 into word2.",
        input_spec="word1: str, word2: str",
        expected_interface="def edit_distance(word1: str, word2: str) -> int:",
        entrypoint="edit_distance",
        hidden_tests=[
            "assert edit_distance('', '') == 0",
            "assert edit_distance('horse', 'ros') == 3",
            "assert edit_distance('intention', 'execution') == 5",
            "assert edit_distance('abc', '') == 3",
        ],
        reference_solution=(
            "def edit_distance(word1: str, word2: str) -> int:\n"
            "    m, n = len(word1), len(word2)\n"
            "    dp = list(range(n + 1))\n"
            "    for i in range(1, m + 1):\n"
            "        prev = dp[0]\n"
            "        dp[0] = i\n"
            "        for j in range(1, n + 1):\n"
            "            cur = dp[j]\n"
            "            if word1[i - 1] == word2[j - 1]:\n"
            "                dp[j] = prev\n"
            "            else:\n"
            "                dp[j] = 1 + min(prev, dp[j], dp[j - 1])\n"
            "            prev = cur\n"
            "    return dp[n]\n"
        ),
    ),
    _task(
        task_id="te_algo_03",
        split="test",
        category="algorithmic",
        difficulty="hard",
        title="Number of Connected Islands",
        prompt="Count connected components of '1's (4-directionally adjacent) in a 2D grid of '0' and '1' characters.",
        input_spec="grid: list[list[str]]",
        expected_interface="def count_islands(grid: list[list[str]]) -> int:",
        entrypoint="count_islands",
        hidden_tests=[
            "assert count_islands([]) == 0",
            "assert count_islands([['1','1','0','0'],['1','1','0','0'],['0','0','1','0'],['0','0','0','1']]) == 3",
            "assert count_islands([['0','0'],['0','0']]) == 0",
        ],
        reference_solution=(
            "from collections import deque\n"
            "def count_islands(grid: list[list[str]]) -> int:\n"
            "    if not grid or not grid[0]:\n"
            "        return 0\n"
            "    rows, cols = len(grid), len(grid[0])\n"
            "    seen = set()\n"
            "    islands = 0\n"
            "    for r in range(rows):\n"
            "        for c in range(cols):\n"
            "            if grid[r][c] == '1' and (r, c) not in seen:\n"
            "                islands += 1\n"
            "                q = deque([(r, c)])\n"
            "                seen.add((r, c))\n"
            "                while q:\n"
            "                    cr, cc = q.popleft()\n"
            "                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n"
            "                        nr, nc = cr + dr, cc + dc\n"
            "                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == '1' and (nr, nc) not in seen:\n"
            "                            seen.add((nr, nc))\n"
            "                            q.append((nr, nc))\n"
            "    return islands\n"
        ),
    ),
    _task(
        task_id="te_data_01",
        split="test",
        category="data_processing",
        difficulty="easy",
        title="CSV Row Totals",
        prompt="Parse rows of 'item,qty,unit_price' strings, skip invalid rows or negative values, and return total spend per item rounded to 2 decimals.",
        input_spec="rows: list[str]",
        expected_interface="def summarize_sales(rows: list[str]) -> dict[str, float]:",
        entrypoint="summarize_sales",
        hidden_tests=[
            "assert summarize_sales([]) == {}",
            "assert summarize_sales(['pen,2,1.5', 'book,1,12.0', 'pen,3,1.5', 'bad,row']) == {'pen': 7.5, 'book': 12.0}",
            "assert summarize_sales(['pen,-1,2.0']) == {}",
        ],
        reference_solution=(
            "def summarize_sales(rows: list[str]) -> dict[str, float]:\n"
            "    totals = {}\n"
            "    for raw in rows:\n"
            "        parts = [p.strip() for p in raw.split(',')]\n"
            "        if len(parts) != 3 or not parts[0]:\n"
            "            continue\n"
            "        try:\n"
            "            qty = int(parts[1])\n"
            "            price = float(parts[2])\n"
            "        except ValueError:\n"
            "            continue\n"
            "        if qty < 0 or price < 0:\n"
            "            continue\n"
            "        totals[parts[0]] = round(totals.get(parts[0], 0.0) + qty * price, 2)\n"
            "    return totals\n"
        ),
    ),
    _task(
        task_id="te_data_02",
        split="test",
        category="data_processing",
        difficulty="medium",
        title="Merge Dictionaries Summing Numeric Values",
        prompt="Combine a list of dict[str, int] by summing values for shared keys.",
        input_spec="dicts: list[dict[str, int]]",
        expected_interface="def merge_sum_dicts(dicts: list[dict[str, int]]) -> dict[str, int]:",
        entrypoint="merge_sum_dicts",
        hidden_tests=[
            "assert merge_sum_dicts([]) == {}",
            "assert merge_sum_dicts([{'a': 2, 'b': 1}, {'b': 4, 'c': -1}]) == {'a': 2, 'b': 5, 'c': -1}",
        ],
        reference_solution=(
            "def merge_sum_dicts(dicts: list[dict[str, int]]) -> dict[str, int]:\n"
            "    out = {}\n"
            "    for d in dicts:\n"
            "        for k, v in d.items():\n"
            "            out[k] = out.get(k, 0) + v\n"
            "    return out\n"
        ),
    ),
    _task(
        task_id="te_edge_01",
        split="test",
        category="edge_case",
        difficulty="easy",
        title="Truncate Text With Ellipsis",
        prompt="Truncate text to at most max_len characters, appending '...' if truncated. If max_len <= 3, return '.' * max_len when text is longer (or '' if max_len <= 0).",
        input_spec="text: str, max_len: int",
        expected_interface="def truncate_ellipsis(text: str, max_len: int) -> str:",
        entrypoint="truncate_ellipsis",
        hidden_tests=[
            "assert truncate_ellipsis('hello', 10) == 'hello'",
            "assert truncate_ellipsis('hello world', 8) == 'hello...'",
            "assert truncate_ellipsis('hello', 2) == '..'",
            "assert truncate_ellipsis('hello', 0) == ''",
        ],
        reference_solution=(
            "def truncate_ellipsis(text: str, max_len: int) -> str:\n"
            "    if max_len <= 0:\n"
            "        return ''\n"
            "    if len(text) <= max_len:\n"
            "        return text\n"
            "    if max_len <= 3:\n"
            "        return '.' * max_len\n"
            "    return text[:max_len - 3] + '...'\n"
        ),
    ),
    _task(
        task_id="te_edge_02",
        split="test",
        category="edge_case",
        difficulty="hard",
        title="Evaluate Reverse Polish Notation",
        prompt="Evaluate an RPN token list supporting +, -, *, and integer truncation toward zero for /. Raise ValueError on invalid stack or division by zero.",
        input_spec="tokens: list[str]",
        expected_interface="def eval_rpn(tokens: list[str]) -> int:",
        entrypoint="eval_rpn",
        hidden_tests=[
            "assert eval_rpn(['2', '1', '+', '3', '*']) == 9",
            "assert eval_rpn(['4', '13', '5', '/', '+']) == 6",
            "assert eval_rpn(['-7', '2', '/']) == -3",
            "for bad in [[], ['1', '+'], ['4', '0', '/']]:\n    try:\n        eval_rpn(bad)\n        assert False\n    except ValueError:\n        pass",
        ],
        reference_solution=(
            "def eval_rpn(tokens: list[str]) -> int:\n"
            "    stack = []\n"
            "    for tok in tokens:\n"
            "        if tok in {'+', '-', '*', '/'}:\n"
            "            if len(stack) < 2:\n"
            "                raise ValueError('insufficient operands')\n"
            "            b = stack.pop()\n"
            "            a = stack.pop()\n"
            "            if tok == '+':\n"
            "                stack.append(a + b)\n"
            "            elif tok == '-':\n"
            "                stack.append(a - b)\n"
            "            elif tok == '*':\n"
            "                stack.append(a * b)\n"
            "            else:\n"
            "                if b == 0:\n"
            "                    raise ValueError('division by zero')\n"
            "                stack.append(int(a / b))\n"
            "        else:\n"
            "            stack.append(int(tok))\n"
            "    if len(stack) != 1:\n"
            "        raise ValueError('invalid expression')\n"
            "    return stack[0]\n"
        ),
    ),
]


def main() -> None:
    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    refs: dict[str, str] = {}

    for payload, ref_src in TASKS_WITH_SOLUTIONS:
        task = CodingTask.from_dict(payload)
        # Verify reference solution passes all hidden tests cleanly in isolated namespace
        ns: dict = {}
        exec(compile(ref_src, f"<{task.task_id}_ref>", "exec"), ns)
        for idx, test_code in enumerate(task.hidden_tests):
            exec(compile(test_code, f"<{task.task_id}_test_{idx}>", "exec"), ns)
        by_split[task.split].append(payload)
        refs[task.task_id] = ref_src

    for split_name, rows in by_split.items():
        out_path = ROOT / "benchmarks" / split_name / "tasks.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n",
            encoding="utf-8",
        )

    ref_path = ROOT / "benchmarks" / "reference_solutions.json"
    ref_path.write_text(json.dumps(refs, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    splits = load_all_splits(ROOT / "benchmarks")
    report = check_split_leakage(splits, jaccard_threshold=0.85)
    assert report.is_clean, f"Leakage detected: {report}"
    counts = {k: len(v) for k, v in splits.items()}
    print(f"Benchmark generated & verified cleanly: {counts}, total={sum(counts.values())}")


if __name__ == "__main__":
    main()

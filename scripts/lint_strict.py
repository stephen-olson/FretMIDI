#!/usr/bin/env python3
"""
Felt Strict Architecture, Type-Safety & AI-Lint Gate.

Derived from first-principles analysis (rejecting arbitrary max-lines-per-function
splitting dogma in favor of semantic compression, discriminated unions, boundary
parsing, and mechanical invariants):

  1. Global Complexity & Size Budget (2.4-4x reduction from 29,510 LOC / 4,333 branches):
       - Total runtime LOC (src/ + docs/*.{html,js}) <= 12,000
       - Total runtime branches (if, for, while, case, ?, catch) <= 1,900
  2. Strict Typing & Exhaustiveness:
       - Zero `@ts-ignore`, `@ts-nocheck`, `as any`, `: any`, `<any>` in JS/TS
       - Mandatory `assertNever` exhaustiveness guard in every JS discriminated-union module
       - Runs `tsc -p tsconfig.json --noEmit` with full `strict` + `noUncheckedIndexedAccess`
  3. Anti-Slop & Real-Time Audio Safety:
       - Zero empty `catch` blocks in C++ or JS
       - Strict 7-bit ASCII in JUCE PluginProcessor & PluginEditor sources
       - Zero heap allocations (`new `, `malloc`, `.push_back(`, `.resize(`, `.assign(`)
         inside real-time audio callbacks (`processBlock`, `renderAndAdd`, `fm_process`)
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASELINE_LOC = 29510
BASELINE_BRANCHES = 4333
MAX_RUNTIME_LOC = 12000
MAX_RUNTIME_BRANCHES = 1900

BRANCH_RE = re.compile(r"\b(?:if|for|while|case|catch)\b|(?<!\?)\?(?![.?])")
COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
COMMENT_LINE_RE = re.compile(r"//[^\n]*")
STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`', re.DOTALL)


def strip_comments_and_strings(src: str, is_html: bool = False) -> str:
    if is_html:
        scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", src, re.DOTALL | re.IGNORECASE)
        src = "\n".join(scripts)
    src = COMMENT_BLOCK_RE.sub("", src)
    src = COMMENT_LINE_RE.sub("", src)
    src = STRING_RE.sub('""', src)
    return src


def runtime_files() -> list[str]:
    out: list[str] = []
    for pat in ("src/**/*.h", "src/**/*.cpp", "docs/*.html", "docs/*.js", "docs/wasm/*.js"):
        for p in sorted(glob.glob(os.path.join(ROOT, pat), recursive=True)):
            base = os.path.basename(p)
            if base == "fretmidi_wasm.js":  # Emscripten generated loader
                continue
            if p not in out:
                out.append(p)
    return out


def check_realtime_no_alloc(path: str, text: str, errors: list[str]) -> None:
    rt_anchors = ("FretMIDIProcessor::processBlock(", "void renderAndAdd(", "int fm_process(")
    banned = ("new ", "std::malloc(", "malloc(", ".push_back(", ".resize(", ".assign(")
    for anchor in rt_anchors:
        idx = text.find(anchor)
        if idx < 0:
            continue
        brace = text.find("{", idx)
        if brace < 0:
            continue
        depth = 0
        end = brace
        for i in range(brace, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        body = strip_comments_and_strings(text[brace:end])
        for tok in banned:
            if tok in body:
                rel = os.path.relpath(path, ROOT)
                errors.append(f"[RT-ALLOC] Banned `{tok.strip()}` inside `{anchor}` in {rel}")


def check_cross_lang_params(errors: list[str]) -> None:
    cpp_path = os.path.join(ROOT, "src", "dsp", "FeltTypes.h")
    js_path = os.path.join(ROOT, "docs", "app.js")
    if not (os.path.exists(cpp_path) and os.path.exists(js_path)):
        return
    cpp_txt = open(cpp_path, "r", encoding="utf-8").read()
    js_txt = open(js_path, "r", encoding="utf-8").read()
    m_cpp = re.search(r"enum\s+class\s+ParamId\s*:\s*uint8_t\s*\{(.*?)\};", cpp_txt, re.DOTALL)
    m_js = re.search(r"const\s+P\s*=\s*Object\.freeze\(\{(.*?)\}\);", js_txt, re.DOTALL)
    if not m_cpp or not m_js:
        errors.append("[PARAM-SYNC] Could not locate `enum class ParamId` or `const P = Object.freeze`")
        return
    cpp_items: dict[str, int] = {}
    cur = 0
    for tok in strip_comments_and_strings(m_cpp.group(1)).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = [x.strip() for x in tok.split("=", 1)]
            cur = int(v)
        else:
            k = tok
        if k != "Count":
            cpp_items[k] = cur
            cur += 1
    js_items = {k: int(v) for k, v in re.findall(r"(\w+)\s*:\s*(\d+)", m_js.group(1))}
    if len(cpp_items) != len(js_items) or sorted(cpp_items.values()) != sorted(js_items.values()):
        errors.append(f"[PARAM-SYNC] C++ ParamId ({len(cpp_items)}) != JS P ({len(js_items)})")
        return
    cpp_by_idx = {v: k.lower() for k, v in cpp_items.items()}
    for jk, jv in js_items.items():
        if cpp_by_idx.get(jv) != jk.lower():
            errors.append(f"[PARAM-SYNC] Ordinal {jv} mismatch: C++ `{cpp_by_idx.get(jv)}` vs JS `{jk}`")


def main() -> int:
    files = runtime_files()
    total_loc = 0
    total_branches = 0
    errors: list[str] = []
    rows: list[tuple[str, int, int]] = []

    for f in files:
        rel = os.path.relpath(f, ROOT)
        raw = open(f, "rb").read()
        if rel.startswith("src/Plugin"):
            bad = [i for i, b in enumerate(raw) if b > 127]
            if bad:
                errors.append(f"[ASCII] Non-7-bit-ASCII byte at offset {bad[0]} in {rel}")
        text = raw.decode("utf-8", errors="replace")
        loc = len(text.splitlines())
        cleaned = strip_comments_and_strings(text, is_html=rel.endswith(".html"))
        branches = len(BRANCH_RE.findall(cleaned))
        total_loc += loc
        total_branches += branches
        rows.append((rel, loc, branches))

        # Ban empty catch blocks
        if re.search(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*\}", cleaned):
            errors.append(f"[EMPTY-CATCH] Swallowed exception in {rel}")

        # JS/TS strictness checks
        if rel.endswith(".js") or rel.endswith(".d.ts"):
            for bad_pat, label in (
                (r"@ts-ignore", "@ts-ignore"),
                (r"@ts-nocheck", "@ts-nocheck"),
                (r"@ts-expect-error", "@ts-expect-error"),
                (r"\bas\s+any\b", "as any"),
                (r":\s*any\b", ": any"),
                (r"<\s*any\s*>", "<any>"),
                (r"@type\s*\{\s*any\s*\}", "@type {any}"),
                (r"@param\s*\{\s*any\s*\}", "@param {any}"),
            ):
                if re.search(bad_pat, text):
                    errors.append(f"[ANY-BAN] Forbidden `{label}` in {rel}")
            if not text.lstrip().startswith("// @ts-check") and not rel.endswith(".d.ts"):
                errors.append(f"[TS-CHECK] Missing `// @ts-check` header in {rel}")

        if rel in ("docs/app.js", "docs/wasm/fretmidi-worklet.js"):
            if "assertNever" not in text:
                errors.append(f"[UNION-EXHAUSTIVE] Missing `assertNever` exhaustiveness check in {rel}")

        if rel.endswith((".h", ".cpp")):
            check_realtime_no_alloc(f, text, errors)

    print("=== Felt Runtime Complexity & Compression Report ===")
    for rel, loc, br in sorted(rows, key=lambda r: -r[1]):
        print(f"  {rel:34s} {loc:6d} LOC   {br:5d} branches")
    loc_ratio = BASELINE_LOC / max(1, total_loc)
    br_ratio = BASELINE_BRANCHES / max(1, total_branches)
    print("-" * 58)
    print(f"  TOTAL RUNTIME: {total_loc:6d} LOC (was {BASELINE_LOC}, {loc_ratio:.2f}x cut; max {MAX_RUNTIME_LOC})")
    print(f"  TOTAL BRANCH:  {total_branches:6d} br  (was {BASELINE_BRANCHES}, {br_ratio:.2f}x cut; max {MAX_RUNTIME_BRANCHES})")

    if total_loc > MAX_RUNTIME_LOC:
        errors.append(f"[LOC-BUDGET] {total_loc} LOC exceeds {MAX_RUNTIME_LOC} ceiling")
    if total_branches > MAX_RUNTIME_BRANCHES:
        errors.append(f"[BRANCH-BUDGET] {total_branches} branches exceeds {MAX_RUNTIME_BRANCHES} ceiling")

    check_cross_lang_params(errors)

    # Run TypeScript strict checker (prefer repo-local node_modules, then PATH, then /tmp fallback)
    tsc_candidates = (
        os.path.join(ROOT, "node_modules", ".bin", "tsc"),
        shutil.which("tsc") or "",
        "/tmp/felt_lint/node_modules/.bin/tsc",
    )
    tsc_bin = next((p for p in tsc_candidates if p and os.path.exists(p)), "")
    if tsc_bin and os.path.exists(os.path.join(ROOT, "docs", "app.js")):
        res = subprocess.run(
            [tsc_bin, "-p", os.path.join(ROOT, "tsconfig.json"), "--noEmit"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            errors.append(f"[TSC-STRICT] TypeScript errors:\n{res.stdout}{res.stderr}")
        else:
            print("  [PASS] TypeScript `tsc --strict --checkJs --noUncheckedIndexedAccess`: 0 errors")
    else:
        errors.append("[TSC-STRICT] Missing `tsc` binary (run `npm install`) or docs/app.js")

    if errors:
        print("\nLINT FAILURES:")
        for e in errors:
            print("  -", e)
        return 1

    print("  [PASS] All strict typing, RT zero-alloc, ASCII, & 2.5-4x compression gates passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

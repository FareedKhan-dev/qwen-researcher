"""Break long code lines in the notebook's sections, without changing what the code means.

    .venv/Scripts/python.exe tools/wrap_code.py [--width 140] [--apply]

Strings that were split over two lines are first joined again. Then every line over the width is broken inside
brackets: after a comma if there is one in the right half of the line, else before `for`, `if`, `else`, `and`, `or` or
`+`, else between two words of a long string. Short strings are never cut. The syntax tree of every cell has to be the
same before and after, or nothing is written.
"""

import argparse
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OPEN, CLOSE, WORDS = "([{", ")]}", {"for", "if", "else", "and", "or"}
COMMA, WORD, STRING = 0, 1, 2
LONG_STRING, SHORTEST_PART = 48, 14


def same(a: str, b: str) -> bool:
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return False


def join_strings(source: str) -> str:
    """Put a string that goes on in the next line back together, as long as the code stays the same."""
    lines, i = source.split("\n"), 0
    while i + 1 < len(lines):
        m = re.match(r'^\s*(f?)"', lines[i + 1])
        if m and lines[i].endswith('"') and not lines[i].endswith('""') and not lines[i + 1].lstrip().startswith('"""'):
            joined = lines[i][:-1] + lines[i + 1][m.end():]
            new = lines[:i] + [joined] + lines[i + 2:]
            if same(source, "\n".join(new)):
                lines, source = new, "\n".join(new)
                continue
        i += 1
    return source


def breaks(source: str, row: int) -> list[tuple[int, int, int, int, str]]:
    """Places where line `row` may be broken: (kind, depth, column, column to align with, text around the break)."""
    out, stack, strings, parts, fields = [], [], [], [], 0
    for kind, text, (r, c), (r2, c2), _ in tokenize.generate_tokens(io.StringIO(source).readline):
        here = stack[-1][1] if stack and stack[-1][0] == row else -1
        if kind == tokenize.FSTRING_START:
            strings.append((re.sub(r"['\"].*", "", text), text[-1], r, c))
        elif kind == tokenize.FSTRING_END:
            prefix, quote, r0, c0 = strings.pop()
            if not strings and r0 == row == r and c2 - c0 >= LONG_STRING:
                out += [(STRING, len(stack), x, c0, f"{quote}\n{prefix}{quote}") for x in parts if x - c0 >= SHORTEST_PART and c2 - x >= SHORTEST_PART]
            parts = [] if not strings else parts
        elif kind == tokenize.FSTRING_MIDDLE and r == row == r2 and len(strings) == 1 and stack and not (set(text) & set("{}\\")) and c2 - c == len(text):
            parts += [c + m.end() for m in re.finditer(r" (?=\S)", text)]
        elif kind == tokenize.OP and len(strings) == 1 and text in "{}":
            fields += 1 if text == "{" else -1
            if fields == 0 and r == row and stack:
                parts.append(c2)
        elif kind == tokenize.STRING and r == row == r2 and stack and not strings and text[0] == '"' and "\\" not in text and len(text) >= LONG_STRING:
            out += [(STRING, len(stack), c + 1 + m.end(), c, '"\n"') for m in re.finditer(r" (?=\S)", text[1:-1])
                    if m.end() >= SHORTEST_PART and len(text) - m.end() >= SHORTEST_PART]
        elif kind == tokenize.OP and not strings:
            if text in OPEN:
                stack.append((r, c2))
            elif text in CLOSE:
                stack.pop()
            elif r == row and stack and text == ",":
                out.append((COMMA, len(stack), c2 + 1, here, "\n"))
            elif r == row and stack and text == "+":
                out.append((WORD, len(stack), c, here, "\n"))
        elif kind == tokenize.NAME and text in WORDS and r == row and stack and not strings:
            out.append((WORD, len(stack), c, here, "\n"))
    return out


def wrap(source: str, width: int) -> str:
    """The same code with every line that can be broken brought down to `width`."""
    row = 1
    while True:
        lines = source.split("\n")
        if row > len(lines):
            return source
        line = lines[row - 1]
        if len(line) > width:
            indent = len(line) - len(line.lstrip())
            fits = [b for b in breaks(source, row) if indent + 24 <= b[2] <= width - 1 and line[b[2]:].strip()]
            right = [b for b in fits if b[2] >= 0.45 * width]
            if fits:
                _, _, col, align, around = min(right or fits, key=lambda b: (b[0], b[1], -b[2]))
                before, after = around.split("\n")
                at = indent if align < 0 else align if align <= 0.55 * width else indent + 4  # -1: the bracket was opened earlier
                lines[row - 1:row] = [(line[:col] + before).rstrip(), " " * at + after + (line[col:] if after else line[col:].lstrip())] if not after \
                    else [line[:col] + before, " " * at + after + line[col:]]
                source = "\n".join(lines)
        row += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=140)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    changed = left = 0
    for path in sorted((ROOT / "notebook" / "sections").glob("*.txt")):
        parts = re.split(r"(?m)^(%% (?:md|code).*)$", path.read_text(encoding="utf-8"))
        for i in range(1, len(parts), 2):
            if not parts[i].startswith("%% code"):
                continue
            old = parts[i + 1]
            new = wrap(join_strings(old), a.width)
            if not same(old, new):
                sys.exit(f"{path.name}: a cell would change its meaning; nothing written")
            changed += new != old
            over = [x for x in new.split("\n") if len(x) > a.width]
            left += len(over)
            for x in over:
                print(f"  still long  {path.name} [{len(x)}] {x.strip()[:110]}")
            parts[i + 1] = new
        if a.apply:
            path.write_text("".join(parts), encoding="utf-8", newline="\n")
    print(f"  {changed} cells laid out again, {left} lines still over {a.width}, every syntax tree unchanged{'' if a.apply else ' (nothing written)'}")


if __name__ == "__main__":
    main()

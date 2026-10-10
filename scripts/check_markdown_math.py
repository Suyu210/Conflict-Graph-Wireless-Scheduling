"""Check known GitHub math risks, without changing files or compiling TeX.

This deliberately small scanner handles math fences and same-line dollar math.
It ignores other fenced code and matched backtick spans; it is not a complete
Markdown parser. Unpaired dollar amounts beginning with a digit are treated as
currency. Use code spans for literal syntax examples and escaped dollars in prose.

GitHub policy snapshot, observed 2026-10-04 (not a permanent or complete spec):
https://github.githubassets.com/assets/chunk-lazy-element-math-renderer-1c2016bc486d9b6f.js
The frontend can change independently of this repository. Passing these checks
cannot establish that GitHub's HTML processing and renderer will succeed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
import sys


FORBIDDEN_MACROS = (
    "DeclareMathOperator", "DeclarePairedDelimiters", "renewtagform", "newtagform",
    "colorbox", "fcolorbox", "hphantom", "vphantom", "phantom", "operatorname",
    "Newextarrow", "definecolor", "mathchoice", "unicode", "mmlToken",
)
FORMULA_LIMIT = 1000
PAGE_LIMIT = 2000
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)$")
BACKTICKS = re.compile(r"`+")
DOLLARS = re.compile(r"\$+")


@dataclass(frozen=True)
class Issue:
    line: int
    code: str
    message: str


@dataclass(frozen=True)
class Formula:
    line: int
    text: str
    display: bool
    protected_inline: bool = False

    @property
    def brace_score(self) -> int:
        # GitHub counts even escaped braces, and adds 1 for every expression.
        return self.text.count("{") + 1


@dataclass
class Scan:
    formulas: list[Formula] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)


def escaped(text: str, index: int) -> bool:
    start = index
    while start and text[start - 1] == "\\":
        start -= 1
    return (index - start) % 2 == 1


def mask_code_spans(text: str) -> str:
    masked = list(text)
    position = 0
    while opening := BACKTICKS.search(text, position):
        position = opening.end()
        if escaped(text, opening.start()):
            continue
        closing = BACKTICKS.search(text, position)
        while closing and len(closing.group()) != len(opening.group()):
            closing = BACKTICKS.search(text, closing.end())
        if closing is None:
            continue
        # GitHub also supports $`inline math`$; this is math, not a code sample.
        before, after = opening.start() - 1, closing.end()
        position = after
        if (before >= 0 and text[before] == "$" and not escaped(text, before)
                and after < len(text) and text[after] == "$"):
            continue
        for index in range(opening.start(), after):
            if masked[index] != "\n":
                masked[index] = " "
    return "".join(masked)


def check_formula(scan: Scan, formula: Formula) -> None:
    scan.formulas.append(formula)
    text = formula.text
    for macro in FORBIDDEN_MACROS:
        # These are substring checks in the actual frontend, not TeX token tests.
        if any(prefix + macro in text for prefix in ("\\", "\\$", "\\${")):
            scan.issues.append(Issue(formula.line, "forbidden-macro",
                                     f"GitHub blocks \\{macro}; use supported notation (e.g. \\mathrm)."))
    for match in re.finditer(r"[<>]", text):
        # A TeX backslash does not protect angle brackets during HTML parsing.
        line = formula.line + text.count("\n", 0, match.start())
        scan.issues.append(Issue(line, "raw-angle",
                                 "Use \\lt or \\gt instead of raw < or > inside math."))
    if formula.display and any(not escaped(text, m.start()) for m in DOLLARS.finditer(text)):
        scan.issues.append(Issue(formula.line, "nested-delimiter",
                                 "Do not wrap fenced math in $ or $$; use \\$ for a literal dollar."))
    if not formula.display and any(not escaped(text, m.start())
                                   for m in re.finditer(r"\\\|", text)):
        scan.issues.append(Issue(formula.line, "inline-norm",
                                 "Use \\lVert and \\rVert instead of inline \\|."))
    if not formula.display and not formula.protected_inline:
        # Plain dollar math still passes through Markdown before TeX rendering.
        # The backtick-wrapped form preserves these tokens in inline formulas.
        risks = (
            (r"\\[{}]", "inline-set-braces", "escaped set braces"),
            (r"\*", "inline-asterisk", "asterisks"),
            (r"\|", "inline-pipe", "vertical bars"),
        )
        for pattern, code, description in risks:
            if any(not escaped(text, match.start()) for match in re.finditer(pattern, text)):
                scan.issues.append(Issue(formula.line, code,
                                         f"Protect {description} with $`...`$ inline math; "
                                         "use \\lvert/\\rvert for bars inside Markdown tables."))
    if formula.brace_score > FORMULA_LIMIT:
        scan.issues.append(Issue(formula.line, "formula-budget",
                                 f"GitHub brace score {formula.brace_score} exceeds {FORMULA_LIMIT}."))


def check_prose(scan: Scan, text: str, first_line: int) -> None:
    text = mask_code_spans(text)
    tokens = [m for m in DOLLARS.finditer(text) if not escaped(text, m.start())]
    index = 0
    while index < len(tokens):
        opening = tokens[index]
        line = first_line + text.count("\n", 0, opening.start())
        if len(opening.group()) > 1:
            scan.issues.append(Issue(line, "bare-display",
                                     "Use a fenced math block instead of bare $$ delimiters."))
            closing_index = next((i for i in range(index + 1, len(tokens))
                                  if len(tokens[i].group()) > 1), None)
            if closing_index is None:
                scan.issues.append(Issue(line, "unclosed-display", "Unclosed $$ math delimiter."))
                return
            closing = tokens[closing_index]
            check_formula(scan, Formula(line, text[opening.end():closing.start()], True))
            index = closing_index + 1
            continue
        closing = tokens[index + 1] if index + 1 < len(tokens) else None
        content = text[opening.end():closing.start()] if closing else ""
        paired = (closing is not None and len(closing.group()) == 1 and "\n" not in content)
        # Avoid interpreting "$5 and $10" as a formula. Explicit "$5$" is math.
        currency_pair = paired and content[:1].isdigit() and content[-1:].isspace()
        if paired and not currency_pair:
            protected = content.startswith("`") and content.endswith("`")
            if protected:
                content = content[1:-1]
            check_formula(scan, Formula(line, content, False, protected))
            index += 2
            continue
        following = text[opening.end():].split("\n", 1)[0]
        previous = text[opening.start() - 1:opening.start()] if opening.start() else ""
        obvious_open = bool(following and not following[0].isspace() and not following[0].isdigit())
        previous_word = re.search(r"[A-Za-z]+$", text[:opening.start()])
        short_name = previous_word is not None and len(previous_word.group()) == 1
        obvious_close = (not following and bool(previous and not previous.isspace())) or (
            following[:1].isspace() and (short_name or previous in (")", "]", "}")))
        if not currency_pair and (obvious_open or obvious_close):
            scan.issues.append(Issue(line, "unclosed-inline",
                                     "Unpaired inline $ delimiter; keep math on one line or use a math fence."))
        index += 1


def scan_markdown(text: str) -> Scan:
    scan = Scan()
    prose: list[str] = []
    prose_line = 1
    fence: tuple[str, int, bool, int] | None = None
    body: list[str] = []
    for line_number, line in enumerate(text.splitlines(keepends=True), 1):
        match = FENCE.match(line.rstrip("\r\n"))
        if fence:
            marker, length, is_math, start = fence
            if (match and match[1][0] == marker and len(match[1]) >= length
                    and not match[2].strip()):
                if is_math:
                    check_formula(scan, Formula(start + 1, "".join(body), True))
                fence, body, prose_line = None, [], line_number + 1
            elif is_math:
                body.append(line)
        elif match and not (match[1][0] == "`" and "`" in match[2]):
            check_prose(scan, "".join(prose), prose_line)
            prose = []
            language = match[2].strip().split(maxsplit=1)
            fence = (match[1][0], len(match[1]), language[:1] == ["math"], line_number)
        else:
            prose.append(line)
    if fence and fence[2]:
        scan.issues.append(Issue(fence[3], "unclosed-fence", "Unclosed math fence."))
        check_formula(scan, Formula(fence[3] + 1, "".join(body), True))
    check_prose(scan, "".join(prose), prose_line)
    score = sum(formula.brace_score for formula in scan.formulas)
    if score > PAGE_LIMIT:
        scan.issues.append(Issue(1, "page-budget", f"GitHub page brace score {score} exceeds {PAGE_LIMIT}."))
    return scan


def tracked_markdown(root: Path | None = None) -> list[Path]:
    location = root or Path.cwd()
    repository = subprocess.run(["git", "-C", str(location), "rev-parse", "--show-toplevel"],
                                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    root = Path(repository.stdout.decode("utf-8").strip())
    result = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    names = result.stdout.decode("utf-8").split("\0")
    return [root / name for name in names if name and Path(name).suffix.lower() == ".md"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path,
                        help="Explicit files to check; default: Git-tracked Markdown in the current repository.")
    args = parser.parse_args(argv)
    try:
        paths = args.files or tracked_markdown()
        paths = list(dict.fromkeys(path.resolve() for path in paths))
        scans = [(path, scan_markdown(path.read_text(encoding="utf-8-sig"))) for path in paths]
    except (OSError, UnicodeError, subprocess.CalledProcessError) as error:
        print(f"Cannot check Markdown: {error}", file=sys.stderr)
        return 2
    for path, scan in scans:
        for issue in sorted(scan.issues, key=lambda item: item.line):
            print(f"{path}:{issue.line}: {issue.code}: {issue.message}", file=sys.stderr)
    count = sum(len(scan.formulas) for _, scan in scans)
    failed = any(scan.issues for _, scan in scans)
    print(f"Checked {len(scans)} Markdown files and {count} formulas; "
          f"{'risks found' if failed else 'static checks passed'}. "
          "This does not guarantee GitHub page rendering.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

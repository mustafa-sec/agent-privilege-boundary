#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [ -d "$HOME/.elan/bin" ]; then
  export PATH="$HOME/.elan/bin:$PATH"
fi

exec "${PYTHON:-python3}" - "$@" <<'PY'
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


EXPECTED_THEOREMS = 34
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
OUTSIDE_COMMENT = re.compile(r'/-|--[^\n]*|r(?P<hashes>#+)?"|"|«')
BLOCK_DELIMITER = re.compile(r"/-|-/")


def code_without_comments(source):
    """Blank comments while retaining their newlines and literal contents."""
    parts = []
    cursor = 0
    while True:
        token = OUTSIDE_COMMENT.search(source, cursor)
        if token is None:
            parts.append(source[cursor:])
            return "".join(parts)

        parts.append(source[cursor:token.start()])
        delimiter = token.group()
        end = token.end()

        if delimiter == "/-":
            depth = 1
            while depth:
                closing = BLOCK_DELIMITER.search(source, end)
                if closing is None:
                    raise ValueError("unterminated block comment")
                depth += 1 if closing.group() == "/-" else -1
                end = closing.end()
        elif not delimiter.startswith("--"):
            if delimiter == '"':
                literal_end = re.compile(r'\\.|"', re.S).finditer(source, end)
                closing = next((item for item in literal_end if item.group() == '"'), None)
                if closing is None:
                    raise ValueError("unterminated string")
                end = closing.end()
            else:
                terminator = "»" if delimiter == "«" else '"' + (token["hashes"] or "")
                closing = source.find(terminator, end)
                if closing == -1:
                    raise ValueError("unterminated quoted literal")
                end = closing + len(terminator)
            parts.append(source[token.start():end])
            cursor = end
            continue

        parts.append(re.sub(r"[^\n]", " ", source[token.start():end]))
        cursor = end


def theorem_names():
    paths = sorted(Path(".").glob("*.lean")) + sorted(Path("OpbpTheory").rglob("*.lean"))
    forbidden = re.compile(r"(?<![\w'])(sorry|axiom|admit)(?![\w'])")
    declaration = re.compile(r"^\s*(?:theorem|lemma)\s+([A-Za-z_][\w']*)", re.M)
    names = []
    violations = []
    for path in paths:
        try:
            code = code_without_comments(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error

        for line_number, line in enumerate(code.splitlines(), 1):
            for match in forbidden.finditer(line):
                violations.append(f"{path}:{line_number}: {match.group()}")
        names.extend(f"OpbpTheory.{name}" for name in declaration.findall(code))

    if violations:
        raise ValueError("forbidden Lean tokens outside comments:\n" + "\n".join(violations))
    if len(names) != EXPECTED_THEOREMS or len(set(names)) != len(names):
        raise ValueError(f"expected {EXPECTED_THEOREMS} distinct named theorems, found {len(set(names))}")
    return names


def audit_axioms(names):
    commands = "import OpbpTheory\n\n"
    commands += "".join(f"#print axioms {name}\n" for name in names)
    result = subprocess.run(
        ["lake", "env", "lean", "--stdin"], input=commands, stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    print(result.stdout, end="", flush=True)
    result.check_returncode()

    diagnostic = re.compile(
        r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])"
    )
    seen = []
    for line in result.stdout.splitlines():
        match = diagnostic.fullmatch(line)
        if match is None:
            raise ValueError(f"unexpected #print axioms output: {line}")
        name, dependencies = match.groups()
        axioms = {entry.strip() for entry in dependencies.split(",")} if dependencies else set()
        if axioms - ALLOWED_AXIOMS:
            raise ValueError(f"{name} uses unapproved axioms: {', '.join(sorted(axioms - ALLOWED_AXIOMS))}")
        seen.append(name)

    if seen != names:
        raise ValueError("#print axioms results did not match the theorem inventory")


def verify():
    names = theorem_names()
    print(f"Scanned Lean source for forbidden tokens and found {len(names)} named theorems.", flush=True)
    version = subprocess.check_output(["lake", "env", "lean", "--version"], encoding="utf-8")
    print(version, end="", flush=True)
    if not re.search(r"\bversion 4\.36\.0(?:,|\s|$)", version):
        raise ValueError("expected Lean 4.36.0")

    subprocess.run(["lake", "build"], check=True)
    subprocess.run(["lake", "env", "leanchecker", "-v", "OpbpTheory"], check=True)
    audit_axioms(names)
    print(f"Verified permitted axioms for all {len(names)} named theorems.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Verify the Release 11 OPBP Lean 4.36.0 library.")
    parser.add_argument("--clean", action="store_true", help="remove .lake after the verification attempt")
    args = parser.parse_args()
    if sys.version_info < (3, 9, 6):
        parser.error("Python 3.9.6 or later is required")

    status = 0
    try:
        verify()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Verification failed: {error}", file=sys.stderr)
        status = 1
    finally:
        if args.clean:
            cache = Path(".lake")
            try:
                if cache.is_symlink():
                    cache.unlink()
                elif cache.exists():
                    shutil.rmtree(cache)
                print("Removed .lake build artifacts.", flush=True)
            except OSError as error:
                print(f"Cleanup failed: {error}", file=sys.stderr)
                status = 1
    return status


raise SystemExit(main())
PY

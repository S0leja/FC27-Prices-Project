"""Pre-commit safety check: block commits that contain secrets or files that don't belong in git.

Checks the STAGED version of each file (what would actually be committed), using only the stdlib.
Run by hand:  python3 scripts/check_secrets.py        Run on commit: via .githooks/pre-commit
Exit code 1 blocks the commit.
"""
import fnmatch
import re
import subprocess
import sys

BLOCKED_NAMES = [".env", ".env.*", "*.pem", "*.key", "*.p12", "kaggle.json", "id_rsa*", "*.keystore",
                 "credentials*", "secrets*", "*.sqlite", "*.db"]
BLOCKED_DIRS = ("data/", ".venv/", "models/")
MAX_BYTES = 2_000_000

PATTERNS = {
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "AWS access key": r"\bAKIA[0-9A-Z]{16}\b",
    "GitHub token": r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}",
    "sk- style API key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "Google API key": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "Kaggle credentials": r"[\"']key[\"']\s*:\s*[\"'][0-9a-f]{32}[\"']",
    "hard-coded secret assignment":
        r"(?i)\b(api[_-]?key|secret|token|passwd|password|auth)[\w-]*\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']",
}


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def main():
    names = git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode().split("\0")
    problems = []
    for path in filter(None, names):
        base = path.rsplit("/", 1)[-1]
        if path.startswith(BLOCKED_DIRS):
            problems.append((path, "lives in a directory that must stay untracked"))
            continue
        if any(fnmatch.fnmatch(base, p) for p in BLOCKED_NAMES) and base != ".env.example":
            problems.append((path, "filename looks like a secret or credentials file"))
            continue
        blob = git("show", f":{path}")
        if len(blob) > MAX_BYTES:
            problems.append((path, f"larger than {MAX_BYTES // 1_000_000} MB; is this data that should be ignored?"))
            continue
        if b"\0" in blob[:8000]:
            problems.append((path, "binary file; review it by hand before committing"))
            continue
        text = blob.decode("utf-8", "replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, pat in PATTERNS.items():
                if re.search(pat, line):
                    problems.append((f"{path}:{lineno}", f"possible {label}"))
    if problems:
        print("COMMIT BLOCKED. Possible secrets or unsafe files staged:\n")
        for where, why in problems:
            print(f"  {where}: {why}")
        print("\nFix: unstage (git restore --staged <file>), remove the secret, read it from an environment variable"
              "\ninstead, and add the file to .gitignore if it should never be tracked.")
        return 1
    print(f"secret check passed ({len(list(filter(None, names)))} staged files)")
    return 0


sys.exit(main())

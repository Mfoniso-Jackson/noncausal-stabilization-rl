"""External pre-registration timestamping (mission playbook Tier 4 item 13).

See docs/preregistration_timestamping.md for the full rationale and trust
model. This script posts a comment to a pinned GitHub issue -- "Pre-
registration timestamp log" -- recording a pre-registration document's
SHA-256 digest and git commit SHA. The comment's `created_at` timestamp
is set server-side by GitHub, not by this script or the local clock, and
is not editable after the fact through any normal API call: a genuine,
external, auditable record that a specific, byte-exact version of a
specific document existed no later than that time.

Usage:
    python3 scripts/timestamp_preregistration.py docs/some_preregistration.md [more_docs.md ...]

Requires `gh` authenticated against REPO below. Appends one row per doc
to docs/preregistration_timestamp_log.csv.
"""

import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "Mfoniso-Jackson/noncausal-stabilization-rl"
LOG_CSV = os.path.join(ROOT, "docs", "preregistration_timestamp_log.csv")
LOG_FIELDNAMES = ["doc_path", "sha256", "git_commit_sha", "github_comment_url", "github_created_at", "issue_number"]

ISSUE_TITLE = "Pre-registration timestamp log"
ISSUE_BODY = (
    "This issue is a pinned, append-only log. Each comment below records a pre-registration "
    "document's SHA-256 digest and git commit SHA at the moment it was timestamped. The "
    "authoritative timestamp for each entry is that comment's own `created_at` field (visible "
    "via the GitHub API or by hovering the comment's displayed time in the web UI), set by "
    "GitHub's servers when the comment was received -- not any text written inside the comment "
    "body itself. See docs/preregistration_timestamping.md in this repository for the full "
    "rationale and trust model. Do not edit or delete existing comments; only new comments "
    "should be added."
)


def sha256_of_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_commit_sha_for(path):
    result = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", path],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    sha = result.stdout.strip()
    if not sha:
        raise RuntimeError(f"{path} has no git history -- commit it before timestamping")
    return sha


def gh_api(args, input_json=None):
    cmd = ["gh", "api"] + args
    result = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True,
        input=json.dumps(input_json) if input_json is not None else None,
        check=True,
    )
    return json.loads(result.stdout)


def find_or_create_log_issue():
    issues = gh_api(["-X", "GET", f"repos/{REPO}/issues?state=all&per_page=100"])
    for issue in issues:
        if issue["title"] == ISSUE_TITLE:
            return issue["number"]
    created = gh_api(["-X", "POST", f"repos/{REPO}/issues", "-f", f"title={ISSUE_TITLE}", "-f", f"body={ISSUE_BODY}"])
    return created["number"]


def post_timestamp_comment(issue_number, doc_path, file_hash, commit_sha):
    body = (
        f"**Document:** `{doc_path}`\n"
        f"**SHA-256:** `{file_hash}`\n"
        f"**Git commit:** `{commit_sha}`\n"
    )
    comment = gh_api(["-X", "POST", f"repos/{REPO}/issues/{issue_number}/comments", "-f", f"body={body}"])
    return comment["html_url"], comment["created_at"]


def load_existing_log():
    if not os.path.exists(LOG_CSV):
        return []
    with open(LOG_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_log_row(row):
    exists = os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def timestamp_document(doc_path, issue_number):
    rel_path = os.path.relpath(os.path.abspath(doc_path), ROOT)
    file_hash = sha256_of_file(doc_path)
    commit_sha = git_commit_sha_for(rel_path)
    comment_url, created_at = post_timestamp_comment(issue_number, rel_path, file_hash, commit_sha)
    row = {
        "doc_path": rel_path,
        "sha256": file_hash,
        "git_commit_sha": commit_sha,
        "github_comment_url": comment_url,
        "github_created_at": created_at,
        "issue_number": issue_number,
    }
    append_log_row(row)
    return row


def main(argv):
    if not argv:
        print("Usage: python3 scripts/timestamp_preregistration.py <doc.md> [more_docs.md ...]", file=sys.stderr)
        return 1
    issue_number = find_or_create_log_issue()
    for doc_path in argv:
        row = timestamp_document(doc_path, issue_number)
        print(f"Timestamped {row['doc_path']} -> {row['github_comment_url']} (created_at {row['github_created_at']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

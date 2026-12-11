# External Pre-Registration Timestamping

Mission playbook Tier 4 item 13: "external, out-of-repository timestamping
of pre-registrations, as a stronger reproducibility guarantee than
reliance on git commit history alone."

## Why git history alone is not enough

Every experiment in this project already follows a pre-registration
discipline: a design document with fixed hypotheses, success criteria,
and sample sizes is written and committed *before* any data is
collected. The git commit history is the current evidence that this
order was followed. But a git commit's author/committer date fields are
local metadata, trivially rewritable by whoever controls the repository,
before a push -- `git commit --date=...` or a rebase can produce a
commit that *claims* to predate some data collection without that claim
being independently checkable by a third party who only has access to
the repository itself. This is a real, if modest, gap: nothing about the
existing workflow actively prevents post-hoc pre-registration dressed up
to look prior.

## The mechanism: GitHub's own server-recorded timestamps

GitHub issue and issue-comment creation times are set **server-side**, at
the moment GitHub's own infrastructure receives the request -- not
supplied by the client, and not editable after the fact through any
normal API call. This is a materially different trust assumption from
local git metadata: a committer can lie about when they made a commit on
their own machine, but they cannot retroactively change the `created_at`
timestamp GitHub's servers already recorded and already served to
anyone who viewed that comment via the public API or web UI before any
attempted edit. This is weaker than a fully decentralized, cryptographic
timestamping service (see "What this does not do" below) but it is a
genuine, external, auditable improvement over relying on local git
history alone, and it required no new infrastructure beyond this
project's existing `gh` access.

**Procedure**, implemented by `scripts/timestamp_preregistration.py`:

1. For a given pre-registration doc already committed to the repository,
   compute its SHA-256 digest from the file's exact current contents.
2. Look up the git commit SHA that introduced (or last changed) that
   file, via `git log -1 --format=%H -- <path>`.
3. Post a comment to this repository's pinned "Pre-registration
   timestamp log" issue (created once; see below), containing the
   document's repository-relative path, its SHA-256 digest, and the git
   commit SHA -- plain, auditable, and sufficient for any third party to
   later verify that a specific, byte-exact version of a specific
   document existed no later than that comment's own `created_at` time.
4. Append a row to `docs/preregistration_timestamp_log.csv` (checked into
   the repository) recording the same information plus the resulting
   comment's URL and GitHub-reported `created_at`, as a convenient local
   index -- the log file is not itself the evidence; the GitHub comment
   is.

Because the repository is public, the issue and its comments are visible
to anyone, including anyone who distrusts the repository owner
specifically -- the point of the exercise.

## What this does not do

This is **not** a cryptographic, decentralized timestamping guarantee
like [OpenTimestamps](https://opentimestamps.org/) (which anchors a hash
into the Bitcoin blockchain via independent calendar servers, giving a
guarantee that does not depend on trusting any single party, including
GitHub). An `opentimestamps-client` package is installable from PyPI in
this environment, but its calendar servers
(`calendar.opentimestamps.org` and similar) are not on this session's
network allowlist, so direct Bitcoin-anchored timestamping could not be
built or tested here. **This mechanism instead trusts GitHub's server
clock and GitHub's own good faith not to retroactively edit a comment's
recorded creation time** -- a much weaker assumption than trusting the
repository owner alone, but not as strong as a trustless cryptographic
proof. If genuine Bitcoin-anchored timestamping is wanted later, the
natural upgrade path is: ask to have the OpenTimestamps calendar-server
hosts added to this environment's network allowlist, then extend
`scripts/timestamp_preregistration.py` to also submit each hash to
`ots stamp` and commit the resulting `.ots` proof file alongside the
GitHub-comment record already described here. The two mechanisms are
complementary, not exclusive.

## Usage

```bash
python3 scripts/timestamp_preregistration.py docs/some_new_preregistration.md
```

Requires `gh` to be authenticated against this repository (already true
in this environment). Posts one comment to the pinned timestamp-log
issue and appends one row to `docs/preregistration_timestamp_log.csv`.
Run this once per new pre-registration document, after it has been
committed (so the git-commit-SHA lookup resolves), as the final step of
that document's own commit-and-push workflow -- not a replacement for
pre-registering before data collection, an additional, externally
auditable record that pre-registration happened when the git history
already says it did.

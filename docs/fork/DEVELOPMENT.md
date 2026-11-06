# Developing and maintaining the fork

## Branches

| Branch | Role |
|---|---|
| `main` | Mirror of CarouselAether `upstream/main`. Never commit to it. Update with `git fetch upstream && git switch main && git merge --ff-only upstream/main`. |
| topic branches (`fix/…`, `feat/…`, `docs/…`) | One subject each, normally started from `main`. A branch that documents or extends another branch's work may start from that branch. Example: `docs/claude-md-backports` starts on the server branch. |
| `develop` | `main` plus a `merge --no-ff` of every topic branch. It is what gets built and run. Never commit to it directly. |
| `backup/…` | Snapshots before a rewrite. Keep them until their content is verified on `develop`. |

**Workflow.**

1. `git switch -c fix/<subject> main`.
2. Make one commit per logical change, with its tests passing.
3. `git switch develop && git merge --no-ff fix/<subject>`.

**When `main` moves.** Rebase unpublished topic branches onto it, or merge `main` into published
ones. Then rebuild `develop` from merges.

**Commit subjects.** Use `component: summary` in English, as upstream does. The body says why,
with the measurement or the reproducer.

**AI co-authors.** A commit written with an AI assistant ends with that assistant's
`Co-Authored-By:` trailer, as any co-author's would. A turboderp cherry-pick keeps upstream's
message as it is, trailers included. This reverses, on 2026-11-06, the rule that dropped such
trailers (L-024); commits made under the old rule are not rewritten.

**Remotes.** `origin` is `Pablo-Aguiar/rocm_exl3`. `upstream` (CarouselAether) and `turboderp`
are fetch-only: their push URLs are set to `DISABLED`. Fetch all three with
`git fetch --multiple turboderp upstream origin`. A plain `git fetch a b c` treats `b` and `c`
as refspecs of `a`.

## Build

```sh
. .venv/bin/activate.fish
rocm_tools/build_rocm10.sh              # non-editable install into site-packages
rocm_tools/build_rocm10.sh -e           # editable
MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1100 rocm_tools/build_rocm10.sh
```

- `--no-build-isolation` is mandatory: it is the script's default.
- Build on disk, never in tmpfs `/tmp` (TOOLS.md).
- After editing `exllamav3/**/*.py`, reinstall (or use `-e`). Scripts import the installed copy,
  not the tree.

## Adding a ROCm change

**C++/CUDA, file compiled as-is.** If the fix is upstream's, cherry-pick it (`-x`). If it is a
ROCm-only change, create a sibling instead:

1. Add the file to `ROCM_EXCLUDE` and to the regex in `hipcc_probe.sh`.
2. Write a header comment explaining the delta.
3. Add an RDNA_NOTES "Why the siblings differ" entry.
4. Add a row in [ARCHITECTURE.md](ARCHITECTURE.md).

**C++/CUDA, file already replaced.** Change the sibling. If the change is an upstream fix, also
cherry-pick it to the upstream file in the same commit.

**Python.** Add a `rocm_py` patch with a switch (PATCHES.md "Rules for new patches"). If editing
an upstream `.py` file is unavoidable, log it in `rocm_patches/UPSTREAM_PY_CHANGES.md`.

**Server and WebUI.** Server or WebUI only (`rocm_tools/`).

- A new request field goes in the Pydantic models **and** in `server.mjs` `translate()`.
- WebUI adaptations go through `adapt.mjs` anchors and are recorded in `UPSTREAM.md`.

**Every change also needs:**

- a change record in [../changes/](../changes/README.md), and a row in
  [TRACEABILITY.md](TRACEABILITY.md);
- an [ENV_VARS.md](ENV_VARS.md) row if it adds a variable;
- the right test tier ([TESTING.md](TESTING.md)).

## Syncing with turboderp (layer B procedure)

1. `git fetch turboderp --tags`
2. List new commits: `git log --no-merges --reverse --format='%h %ad %an | %s' --date=short <last-triaged>..turboderp/master`.
   The last triaged commit is recorded at the top of
   [`UPSTREAM_BACKPORTS.md`](../../rocm_patches/UPSTREAM_BACKPORTS.md).
3. For each commit, look at the files it touches (`git show --name-only`) and classify them:
   - compiled as-is → cherry-pick candidate;
   - excluded → the sibling needs a port too;
   - `parallel/` → n/a (no TP);
   - turboderp's own `exllamav3_ext/rocm/` → n/a for now (ADR-008);
   - tests in the new `tests/<subsystem>/` layout → adapt to this tree's flat `tests/`.
4. Record the verdict in `UPSTREAM_BACKPORTS.md` *before* picking.
5. Pick one commit at a time with `-x`. Pick follow-ups together (ADR-014).
6. Validate with the test tier that covers the touched area.

## Syncing with CarouselAether (layer A procedure)

`upstream/main` is merged into `main` fast-forward. Then rebase or merge the topic branches
and rebuild `develop`.

Layer A's own procedure for syncing to a new turboderp *tag* is RDNA_NOTES "Syncing to a new
upstream release". It covers:

- the drift measurement;
- regenerating siblings by sed, by anchored script, or by three-way merge;
- what went wrong at earlier syncs.

As long as CarouselAether keeps syncing tags, this fork inherits those syncs through `main`.
If CarouselAether stops, this fork has to do the tag syncs itself, or decide ADR-008.

## Before publishing

See PLAN F9:

- license files of the vendored code;
- personal and machine paths;
- the identity of the README;
- the unpushed state of `develop`.

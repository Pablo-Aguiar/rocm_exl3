# Change records

One record per significant change to the fork, old or recent, kept even when a later change
superseded it. Records are grouped by layer (see [../fork/OVERVIEW.md](../fork/OVERVIEW.md)):

| File | Layer | IDs |
|---|---|---|
| [carouselaether.md](carouselaether.md) | CarouselAether ROCm port (`v1.5.3..main`) | `C-001` … |
| [local.md](local.md) | Local `develop` layer (`main..develop`) | `L-001` … |
| [reviews.md](reviews.md) | Findings of the 2026-10-16 / 2026-10-17 reviews, not yet fixed | `R-001` … |

turboderp commits applied verbatim are listed in
[../../rocm_patches/UPSTREAM_BACKPORTS.md](../../rocm_patches/UPSTREAM_BACKPORTS.md) and get a record
here only when they were adapted or carry a ROCm-specific story.

The matrix that ties records to commits, tests and current state is
[../fork/TRACEABILITY.md](../fork/TRACEABILITY.md).

## Evidence labels

Every claim about validation carries one of these labels. A claim without a label is a
description, not a validation.

| Label | Meaning |
|---|---|
| **Proven** | Reproduced here; the log or reproducer is cited. |
| **Validated** | A named test or gate passed on the cited platform; the test is cited. |
| **Reported** | Stated by the original author in a commit message or doc (mostly gfx1151, CarouselAether's machine), not re-run on this fork's machine. |
| **Upstream-confirmed** | A turboderp commit message describes the same defect or fix. |
| **Hypothesis** | Plausible, not demonstrated. |
| **Experimental** | Implemented but off by default or explicitly unvalidated. |
| **Unknown** | Origin or motivation could not be reconstructed from the available evidence. |

Platforms: **gfx1151** is CarouselAether's Strix Halo machine (Radeon 8060S, unified memory,
ROCm 7.2.4 and later the ROCm 10 wheel stack). **gfx1100** is this fork's RX 7900 XT (20 GB,
ROCm 10 pip SDK, Python 3.14, torch `2.15.0.dev+rocm10.0`).

## Record template

```
### X-NNN Title
- **Problem:** original behaviour observed.
- **Root cause:** when known; otherwise "unknown" or a labelled hypothesis.
- **Impact:** functional / performance / stability / precision.
- **Components:** files, functions.
- **Upstream difference:** what differs from turboderp (v1.5.3 base and current master).
- **Solution:** what was done and why.
- **Commits:** shas (8 chars) and related records.
- **Validation:** tests, benchmarks, with an evidence label.
- **Risks / limits:** known regressions, open edges.
- **Status:** active / superseded by X / reverted / pending, plus the switch that disables it.
```

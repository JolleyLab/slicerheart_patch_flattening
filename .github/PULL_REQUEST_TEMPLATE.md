## What does this change, and why?

<!--
Describe the problem or need and the approach. Use "Closes #123" only if
merging this pull request fully resolves the issue; otherwise "Part of #123".
-->

## Validation

<!--
Say how the change was checked, in enough detail that a reviewer can repeat it.
-->
- Tests added or changed:
- Recorded metrics (`tests/metrics/baseline.json`):
- Where the tests ran (OS, Python, CPU or GPU, Warp and VTK versions):
- Not run:

## Checklist

- [ ] `uvx pre-commit run --all-files` passes.
- [ ] `uv run -m pytest` passes locally.
- [ ] If dependencies changed, `uv.lock` is updated in the same pull request.
- [ ] The change is focused, and every commit is signed off (`git commit -s`).

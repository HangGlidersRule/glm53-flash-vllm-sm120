# Contributing

Changes should remain narrowly scoped to the D10 checkpoint.

1. Do not add model weights, prompts, logs, credentials, private paths,
   hostnames, deployment state, or unpinned image references.
2. Preserve exact upstream commits, tree IDs, image IDs, and source hashes.
3. Add focused tests for source-overlay changes.
4. Run:

   ```bash
   python scripts/verify-public-checkpoint.py
   python -m pytest -q
   python -m compileall -q scripts tests docker/glm53-flash
   bash -n examples/launch-d10.sh
   git diff --check
   ```

5. Update `checkpoint.json`, `PROVENANCE.md`, and `VALIDATION.md` when evidence
   or limitations change.

Do not describe an image as published until a registry digest is independently
verified. Do not convert a local Docker image ID into a registry reference.
Performance claims require a directly comparable, reproducible test; the D10
C1 result is explicitly invalidated.

"""Harmonic Reasoning for flow-based VLA policies.

Inspired by the Harmonic Reasoning paradigm introduced in GEN-0, this package enables a single unified VLA model
to sense, reason, and act continuously over overlapping time horizons without System 1/System 2 model splitting
or inference-time guidance:

- `openpi.harmonic.rolling.HarmonicPolicy`: synchronous continuous rolling inference; a drop-in `BasePolicy` that
  returns one clean block of S actions per update and can be served directly with `scripts/serve_policy.py`.
- `openpi.harmonic.streaming.HarmonicStreamRunner`: asynchronous deployment that runs sensing, parallel VLM
  reasoning workers, single-step action-expert (DiT) rolling denoising, and motor execution as four concurrent
  continuous-time streams over an `openpi_client` environment.

See `docs/harmonic_reasoning.md` for full details.
"""

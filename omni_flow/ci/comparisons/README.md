# CI comparisons

This package contains comparison logic that is shared by example manifests:

- `consistency.py`: sample-aligned accuracy checks across deployments.
- `action.py`: numeric A/B checks for generated action tensors.
- `pairwise.py`: image, video, and audio pairwise judging. Video frames are
  sampled through the shared `omni_flow.ci.media` decoder.
- `artifacts.py`: immutable artifact sets consumed by deferred comparisons.
- `prompts.yaml`: the common pairwise judge contract.

One-off baseline migration or snapshot materialization scripts do not belong
here. Baselines are captured and promoted by the normal CI transaction flow.

# Shared example input assets

This directory is the single source of small, version-controlled **input**
fixtures used by examples and CI. Model outputs never belong here. In
particular, files found below an example's `output/` or `request_output/`
directory must not be copied into this directory.

`manifest.yaml` gives every fixture a stable `asset://` ID, checksum,
provenance status, media metadata, and task labels. Consumers should resolve an
ID through the manifest instead of relying on an example-private path.

The repository currently has no version-controlled video input. CI can create
the deterministic `asset://video/synthetic-motion-v1` fixture without a
download:

```bash
python3 omni_flow/ci/assets/scripts/generate_video_fixture.py \
  --output "$CI_ARTIFACT_DIR/fixtures/synthetic_motion_v1.mp4"
```

The generated video is intentionally written to an artifact or temporary
directory, not into the source tree. It is suitable for protocol and load-path
coverage, not for model-quality scoring.

Validate the catalog and all stored checksums with:

```bash
python3 omni_flow/ci/assets/validate.py --json-output /tmp/assets.json
```

When adding an asset:

1. Confirm that it is an input fixture and that redistribution is permitted.
2. Put it below `image/`, `audio/`, or `video/`; large datasets stay outside
   Git and carry a consumer-owned, content-addressed receipt.
3. Add its SHA-256, byte size, metadata, provenance, and labels to the manifest.
4. Reference its `asset://` ID from benchmark cases.

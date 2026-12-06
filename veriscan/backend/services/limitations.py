"""Shared honesty layer: limitations and disclaimer shown everywhere.

These strings are returned by the API, rendered in the web UI and printed in
every PDF report, so the caveat cannot drift between surfaces.
"""

from __future__ import annotations

LIMITATIONS: tuple[str, ...] = (
    "These are screening estimates from independent classifiers, not proof of authenticity, "
    "origin, or tampering.",
    "The AI-generated detector was trained on CIFAKE and the manipulation detector on "
    "CASIA 2.0; neither dataset represents every image source or manipulation type.",
    "Softmax confidence is uncalibrated; treat it as a relative score, and read the full "
    "probability distribution.",
    "Metadata (EXIF/XMP/text chunks) is trivially editable and often stripped by social "
    "platforms, so it can support but never establish a conclusion.",
    "Each Grad-CAM highlights coarse regions that influenced its detector; neither is a "
    "pixel-accurate tampering mask.",
    "Accuracy drops on generators, cameras, compression pipelines and editors that were "
    "not represented in the training data.",
    "This version does not verify C2PA/Content Credentials or cryptographic provenance.",
    "Do not use the output as the sole basis for accusations, moderation decisions, or "
    "legal conclusions. Pair it with provenance, source analysis and human review.",
)

DISCLAIMER = (
    "VeriScan AI is a university research prototype. Its output is a probabilistic "
    "screening signal and must not be presented as evidence that an image is authentic "
    "or fake."
)

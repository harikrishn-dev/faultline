"""Onset estimation module."""

from faultline.onset.cusum import OnsetDistribution, estimate_onset

__all__ = ["OnsetDistribution", "estimate_onset"]

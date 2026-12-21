"""Stable leaf API shared by sensory readers, without adapter imports."""


class SensoryPrefixComplete(Exception):
    """The declared real sensory endpoint completed before the solver suffix."""

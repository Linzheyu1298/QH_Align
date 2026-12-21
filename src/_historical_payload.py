"""Compatibility views of the public configuration files."""
from historical_settings import INPUT_GROUPS, LATIN_BY_GROUP, _model_index

MODEL_IDENTITIES = tuple(identity for identity, _ in _model_index().values())
NATIVE_CONTRACTS = tuple(contract for _, contract in _model_index().values())

"""Native Orbax endpoints in the shared Torch PI engine, without disk conversion.

JAX is a CPU-only serialization boundary. Model arithmetic, flow objective,
sampling and optimization remain Torch/CUDA for both weight origins.
"""
import os

from .pi_fast_droid_runtime import FastDroidRuntime
from .pi_public_runtime import native_orbax_metadata_paths


class RoboDojoOrbaxTorchRuntime(FastDroidRuntime):
    backend_name = 'robodojo_orbax_torch'

    def validate_asset(self, row):
        allowed = ('v6_12_pi05_base', 'v6_12_pi05_eval',
                   'v6_12_pi0_base', 'v6_12_pi0_eval')
        if (row['name'] not in allowed or row['format'] != 'openpi_orbax'
                or row['action_horizon'] != 50 or row['action_dim'] != 32):
            raise ValueError('requires a registered v6-12 native RoboDojo PI endpoint')
        if row['pi05'] != ('pi05' in row['name']):
            raise ValueError('PI family differs from registered endpoint')
        if row['name'].endswith('_eval'):
            required_step = 59999 if row['pi05'] else 60000
            if row.get('training_seed') != 0 or row.get('training_step') != required_step:
                raise ValueError('requires the selected seed-0 RoboDojo endpoint')

    def load_parameters(self, row, model, device):
        with native_orbax_metadata_paths(row['params_root']):
            return super().load_parameters(row, model, device)

    def __init__(self, row, device='cuda:0'):
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        if os.environ['JAX_PLATFORMS'] != 'cpu':
            raise RuntimeError('Orbax serialization uses CPU JAX; policy uses Torch CUDA')
        super().__init__(row, device)
        self.mapping_receipt.update(
            experiment='v6_12', model_arithmetic='torch_cuda',
            orbax_serialization='jax_cpu', converted_weight_files_written=False,
            origin=row['origin'], action_contract='arx_x5_joint14_25Hz_physical')

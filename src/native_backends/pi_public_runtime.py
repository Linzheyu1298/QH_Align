"""Read-only public RoboDojo checkpoint via the central Torch PI interface.

Orbax restoration uses JAX CPU as a file-format bridge. All policy arithmetic
and action sampling use Torch on the one device chosen by the caller.
"""
import os
from contextlib import contextmanager
from pathlib import Path
from .pi_fast_droid_runtime import FastDroidRuntime


@contextmanager
def native_orbax_metadata_paths(params_root):
    """Temporarily restrict Orbax path resolution to process_* files in params_root."""
    from orbax.checkpoint._src.metadata import array_metadata_store
    resolver=array_metadata_store.PathResolver
    original=resolver.get_read_file_paths
    root=Path(params_root).resolve()
    def read_paths(instance,checkpoint_dir,process_index=None):
        paths=original(instance,checkpoint_dir,process_index)
        if process_index is None and Path(checkpoint_dir).resolve()==root:
            return (path for path in paths
                    if path.name.startswith('process_')
                    and path.name.removeprefix('process_').isdigit())
        return paths
    resolver.get_read_file_paths=read_paths
    try:yield
    finally:resolver.get_read_file_paths=original


class PublicOrbaxTorchRuntime(FastDroidRuntime):
    backend_name = 'public_orbax_torch'

    def validate_asset(self, row):
        if (row['name'] != 'public_pi05_robodojo' or row['format'] != 'openpi_orbax'
                or not row['pi05'] or row['action_horizon'] != 50
                or row.get('training_seed') != 0 or row.get('training_step') != 59999):
            raise ValueError('requires the exact public seed-0 step-59999 RoboDojo endpoint')

    def load_parameters(self,row,model,device):
        with native_orbax_metadata_paths(row['params_root']):
            result=super().load_parameters(row,model,device)
        result['source_receipt_sidecars_excluded_from_native_metadata_iterator']=True
        result['original_checkpoint_metadata_changed']=False
        return result

    def __init__(self, row, device='cuda:0'):
        os.environ.setdefault('JAX_PLATFORMS','cpu')
        if os.environ['JAX_PLATFORMS']!='cpu':
            raise RuntimeError('public Orbax restoration requires JAX_PLATFORMS=cpu; model execution uses Torch CUDA')
        super().__init__(row, device)
        self.model.requires_grad_(False).eval()
        self.parameters = []
        self.parameter_names = []
        self.mapping_receipt.update(public_evaluation_only=True,
            model_arithmetic='torch', orbax_restoration='jax_cpu', optimizer_created=False)

    def loss(self, *args, **kwargs):
        raise RuntimeError('public endpoint is read-only')

    def capture_initial(self):
        raise RuntimeError('public endpoint is read-only')

    def reset_initial(self):
        raise RuntimeError('public endpoint is read-only')

"""Published XR1 instruction profile with its original PIL resize restored."""
import json

from . import ROOT, PARENT
from .coliseum_xr1 import Native as ExactInputNative, inherited, SOURCE_REVISION


class Native(ExactInputNative):
    def __init__(self, mid=16, bench='robocoliseum', board='instruction'):
        if (mid,bench,board) != (16,'robocoliseum','instruction'):
            raise ValueError('published XR1 instruction identity required')
        previous = inherited.ROOT
        inherited.ROOT = PARENT
        try:
            inherited.Native.__init__(self,mid,bench,board=board)
        finally:
            inherited.ROOT = previous
        self.stats = {key:self.stats[key] for key in ('q01','q99')}
        update=dict(
            image_processing='unchanged author PIL resize_image bicubic; original processor on CUDA; actual instruction O compared exactly',
            input_recipe_source_revision=SOURCE_REVISION,
            input_profile_revision='xr1_published_instruction_original_PIL_resize.1',
            normalization='unchanged published instruction q01/q99; native original clipped state quantiles; formal forward reads only state stats',
            normalization_reconstructed=False,published_original_norm=True,
            original_published_profile=True,label_profile_approximation=False,
            action_statistics_used_by_formal_forward=False,action_statistics_retained=False,
            output_coordinate_space='normalized60 native model space; no physical-action MSE',
            implementation_revision='restore author PIL resize, retain original specialized instruction statistics and native graph',
        )
        for target in (self.identity,self.initialization,self.contract):target.update(update)

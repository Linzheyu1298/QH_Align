from benchmarks.native_inputs import CAMERAS


class MultiViewHistory:
    cameras = CAMERAS

    def __init__(self, profile, shared_selected_ring=True):
        self.profile = profile

    def __call__(self, item, frames):
        return {frame: item["_history"][frame] for frame in frames}

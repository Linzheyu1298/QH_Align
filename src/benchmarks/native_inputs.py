"""Decode a simulation observation into policy inputs and separate future reference states."""
from __future__ import annotations

import json

import torch

from paths import DATASETS_ROOT

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CASA = dict(base_0_rgb="robot0_agentview_left", right_wrist_0_rgb="robot0_agentview_right",
            left_wrist_0_rgb="robot0_eye_in_hand")


def _rotation(q, order):
    if order == "xyzw":
        q = q[..., [3, 0, 1, 2]]
    norm = q.norm(dim=-1, keepdim=True)
    if not bool((norm > 1e-12).all() & torch.isfinite(norm).all()):
        raise ValueError("Invalid recorded quaternion")
    w, x, y, z = (q / norm).unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), -1).reshape(*q.shape[:-1], 3, 3)


def _reference(p, q, g, order="xyzw"):
    if len(p) != 7 or not bool(torch.isfinite(p).all() & torch.isfinite(g).all()):
        raise ValueError("Seven complete future end-effector states required")
    return dict(position=p.double().clone(), rotation=_rotation(q.double(), order),
                gripper=g.double().clone())


def _item(row, series, images):
    f = row["source_frame"]
    instruction = row.get("instruction") or row["task_text"]
    states = {k: s[f].float().clone() for k, s in series.items()}
    # Some preprocessors allocate target buffers before discarding them; supply shape-compatible empty arrays.
    actions = {k: s.new_zeros((64, 12 if k == "mobile12" else s.numel())) for k, s in states.items()}
    return dict(metadata=dict(row, instruction=instruction, window_start=f, evaluation_seed=0),
                row=dict(row, task_text=instruction), states=states, actions=actions,
                state_chunks={k: v.expand(65, -1) for k, v in states.items()}, decoded_images=images)


def _history(item, series, frames, past):
    f = item["metadata"]["source_frame"]
    item.update(
        decoded_context_images={c: {-15: frames[c][max(0, f-15)]} for c in CAMERAS},
        native_history_images=[frames["cam_head"][i] for i in past],
        _native_context=dict(
            states={k: s[:f+1].float().clone() for k, s in series.items()},
            actions={k: v.new_zeros((f+65, v.size(-1))) for k, v in item["actions"].items()},
            previous_frame_images={c: {str(f): frames[c][max(0, f-1)]} for c in CAMERAS},
        ),
    )


def _hdf5(root, row, mid, motor):
    import h5py
    from torchvision.io import decode_jpeg

    f = row["source_frame"]
    hz = int(row["frequency_hz"])
    past = [f-hz*j for j in range(20, 0, -1) if mid == 17 and f >= hz*j]
    views = [f-20*j for j in range(5, 0, -1) if mid == 50 and f >= 20*j]
    with h5py.File(root / row.get("selected_member", row["source_path"]), "r") as h:
        if float(h["additional_info/frequency"][()]) != hz:
            raise ValueError("Frame rate mismatch")

        def read(arm, field):
            values = h[f"state/{arm}_{field}"][:f+(8 if motor else 1)]
            return torch.as_tensor(values, device="cuda").reshape(len(values), -1)

        arms = ("left", "right")
        grip = [read(a, "ee_joint_states") for a in arms]
        pose = [read(a, "ee_poses") for a in arms]
        joint = [read(a, "arm_joint_states") for a in arms]
        series = {k: torch.cat([v[0], grip[0], v[1], grip[1]], -1)
                  for k, v in (("joint", joint), ("ee", pose))}
        frames = {}
        for cam in CAMERAS:
            ids = {f, max(0, f-1), max(0, f-15), *views}
            if cam == "cam_head":
                ids.update(past)
            source = h[f"vision/{cam}/colors"]
            frames[cam] = {i: decode_jpeg(torch.frombuffer(bytearray(bytes(source[i])), dtype=torch.uint8),
                                          device="cuda") for i in sorted(ids)}
    item = _item(row, series, {c: v[f] for c, v in frames.items()})
    _history(item, series, frames, past)
    item["_history"] = {j: {c: v[j].cpu() for c, v in frames.items()} for j in views}
    ref = None
    if motor:
        ee = torch.stack(pose, 1)[f+1:f+8]
        ref = _reference(ee[..., :3], ee[..., 3:7], torch.cat(grip, 1)[f+1:f+8], "wxyz")
    return item, ref


def _video(path, ids):
    import av

    wanted = set(ids)
    frames = {}
    with av.open(str(path)) as stream:
        for i, frame in enumerate(stream.decode(video=0)):
            if i in wanted:
                frames[i] = torch.as_tensor(frame.to_ndarray(format="rgb24"), device="cuda").permute(2, 0, 1).contiguous()
                if len(frames) == len(wanted):
                    return frames
    raise ValueError(f"Missing frames in {path.name}")


def _states(path, episode):
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=["observation.state"], filters=[("episode_index", "=", episode)])
    return torch.tensor(table["observation.state"].to_pylist(), device="cuda", dtype=torch.float64)


def _casa(root, row, motor):
    layout, f = row["episode_layout"], row["source_frame"]

    def file(key, ext):
        chunk, index = (layout[f"{key}/{x}_index"] for x in ("chunk", "file"))
        return root / row["task_id"] / key / f"chunk-{chunk:03d}" / f"file-{index:03d}.{ext}"

    states = _states(file("data", "parquet"), row["episode_index"])
    if len(states) != row["length"]:
        raise ValueError("Incomplete Casa365 episode")
    offsets = (-6, -4, -2, 0)
    ids = [max(0, f+d) for d in offsets]
    images = {}
    for camera, name in CASA.items():
        key = f"videos/observation.images.{name}"
        start = round(layout[key+"/from_timestamp"] * row["frequency_hz"])
        frames = _video(file(key, "mp4"), [start+i for i in ids])
        images[camera] = torch.stack([frames[start+i] for i in ids])
    item = _item(row, {"mobile12": states}, {k: v[-1] for k, v in images.items()})
    item.update(observation_history=dict(states=states[ids].float(), decoded_images=images, offsets=offsets),
                native_command_context=states.new_zeros((10, 12), dtype=torch.float32))
    x = states[f+1:f+8]
    return item, _reference(x[:, None, 7:10], x[:, None, 10:14], x[:, 14:15]) if motor else None


def _coliseum(root, row, motor):
    if row["board"] == "robust":
        from native_backends.v6_12_add.online import NativeRequestObservations
        path = root / "observations" / row["request_file"]
        with NativeRequestObservations([dict(row, native_request=str(path.resolve()))]) as observations:
            return observations[0], None

    base = root / row["source_dataset_root"]
    f, ep = row["source_frame"], row["episode_index"]
    meta = json.loads((base / "meta/info.json").read_text())
    fields = meta["features"]["observation.state"]["field_descriptions"]
    x = _states(base / f"data/chunk-000/episode_{ep:06d}.parquet", ep)

    def ids(key):
        return fields["state/"+key]["indices"]

    left, right = ids("left_effector/position"), ids("right_effector/position")
    joints = ids("joint/position") + left + right
    if row["board"] == "manip":
        joints += ids("waist/position")
    p, q = ids("end/arm_position"), ids("end/arm_orientation")
    ee = p[:3]+[q[3]]+q[:3]+left+p[3:]+[q[7]]+q[4:7]+right
    series = dict(joint=x[:, joints], ee=x[:, ee])
    series[f"coliseum{len(joints)}"] = series["joint"]
    frames = {c: _video(base / f"videos/chunk-000/observation.images.{name}/episode_{ep:06d}.mp4",
                        [f, max(0, f-1), max(0, f-15)])
              for c, name in zip(CAMERAS, ("top_head", "hand_left", "hand_right"))}
    item = _item(row, series, {c: v[f] for c, v in frames.items()})
    item["metadata"].update(existing_root=str(base),
                            low_dim_file=str(base / f"data/chunk-000/episode_{ep:06d}.parquet"))
    _history(item, series, frames, [])
    y = x[f+1:f+8]
    return item, _reference(y[:, ids("end/position")].reshape(-1, 2, 3),
                            y[:, ids("end/orientation")].reshape(-1, 2, 4), y[:, left+right]) if motor else None


def observation(row, model_id, *, motor=False):
    root = DATASETS_ROOT / row["benchmark"]
    if row["benchmark"] == "robocasa365":
        return _casa(root, row, motor)
    if row["benchmark"] == "robocoliseum":
        return _coliseum(root, row, motor)
    return _hdf5(root, row, model_id, motor)

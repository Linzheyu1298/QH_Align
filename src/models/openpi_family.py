"""OpenPI family adapters: pi0.5 (ID 1), pi0 (ID 4), Spatial Forcing (14), KinRT (15)."""
from __future__ import annotations

import ast
import copy
import inspect
import textwrap
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch

from alignment.controls import GaussianOverride

from .hook_runner import ActionHeadHookRunner, slice_q_scored_view
from .registry import ModelConfigContract


def _compile_ast_patched_function(original_fn: Callable[..., Any], transform: Callable[[ast.FunctionDef], None]) -> Callable[..., Any]:
    """Patch a JAX `sample_actions` function AST in memory to stop after 1 native denoising step."""
    src = textwrap.dedent(inspect.getsource(original_fn))
    tree = ast.parse(src)
    func_def = tree.body[0]
    if not isinstance(func_def, ast.FunctionDef):
        raise TypeError("Expected FunctionDef for JAX sampler patching.")
    transform(func_def)
    ast.fix_missing_locations(tree)
    namespace = dict(original_fn.__globals__)
    exec(compile(tree, inspect.getsourcefile(original_fn) or "<jax_first_step>", "exec"), namespace)
    return namespace[func_def.name]


def _parse_statements(code: str) -> list[ast.stmt]:
    return ast.parse(textwrap.dedent(code)).body


@contextmanager
def jax_first_step_sampler(model: Any, model_id: int) -> Iterator[Callable[..., Any]]:
    """Stop JAX OpenPI derivatives (ID 14 Spatial Forcing, ID 15 KinRT) after 1 action-expert call.

    Uses timestep t=1.0 and the prefix KV cache without applying a solver update.
    """
    original = type(model).sample_actions if model_id == 14 else type(model)._sample_actions_core

    def _transform(fn: ast.FunctionDef) -> None:
        for node in ast.walk(fn):
            if isinstance(node, ast.FunctionDef) and node.name in ("step", "denoise_step"):
                node.body[0] = _parse_statements("x_t, time, _gi, _gh, _gx, _gy, _gt, _gn = carry")[0]
                final = node.body[-1]
                if not isinstance(final, ast.Return):
                    raise RuntimeError("Unexpected JAX solver step return structure.")
                native_ret = copy.deepcopy(final.value if model_id == 14 else final.value.elts[0])
                if not isinstance(native_ret, ast.Tuple) or len(native_ret.elts) != 2:
                    raise RuntimeError("Native JAX solver carry changed.")
                extended = ast.parse(
                    "(x_t, time, _gi + 1, "
                    "_gh.at[_gi].set(suffix_out[:, -self.action_horizon:]), "
                    "_gx.at[_gi].set(x_t), "
                    "_gy.at[_gi].set(v_t), "
                    "_gt.at[_gi].set(time), "
                    "_gn.at[_gi].set(x_t))",
                    mode="eval",
                ).body
                final.value = (
                    extended
                    if model_id == 14
                    else ast.Tuple(elts=[extended, copy.deepcopy(final.value.elts[1])], ctx=ast.Load())
                )
            elif isinstance(node, ast.FunctionDef) and node.name == "cond":
                node.body = _parse_statements("x_t, time, _gi, *_unused = carry\nreturn _gi < 1")

        for idx, stmt in enumerate(fn.body):
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "while_loop"
            ):
                stmt.targets = [
                    ast.Tuple(
                        elts=[ast.Name(id=name, ctx=ast.Store()) for name in ("x_0", "_time", "_gi", "_gh", "_gx", "_gy", "_gt", "_gn")],
                        ctx=ast.Store(),
                    )
                ]
                stmt.value.args[-1] = ast.parse(
                    "(noise, 1.0, jnp.array(0, jnp.int32), _gh0, _gx0, _gx0, jnp.zeros((num_steps,), dtype=jnp.float32), _gx0)",
                    mode="eval",
                ).body
                fn.body[idx:idx] = _parse_statements(
                    "_gh0 = jnp.zeros((num_steps, batch_size, self.action_horizon, self.action_out_proj.kernel.shape[0]), dtype=jnp.bfloat16)\n"
                    "_gx0 = jnp.zeros((num_steps,) + noise.shape, dtype=noise.dtype)"
                )
                break
        else:
            raise RuntimeError("Native JAX while_loop not found in OpenPI sampler.")

        fn.body[-1] = _parse_statements("return x_0, (_gh, _gx, _gy, _gt, noise, _gn), _gi, _gt")[0]

    patched = _compile_ast_patched_function(original, _transform)
    yield patched.__get__(model, type(model))


class OpenPIFamilyAdapter:
    """Unified simulation adapter for OpenPI PyTorch (IDs 1, 4) and JAX (IDs 14, 15) checkpoints.

    Flow-matching contract:
      - Training path: x_t = t * noise + (1 - t) * actions, target v = noise - actions.
      - Native Euler time runs from t=1.0 (noise) to t=0.0 (clean), NFE=10, dt = -1/10.
      - First-call clean estimate: U_clean = x_t - t * Y.
      - Readout module: `action_out_proj` pre-projection input (width 1024, first 4 action tokens).
    """

    SUPPORTED_IDS = (1, 4, 14, 15)

    def __init__(self, policy: Any, contract: ModelConfigContract) -> None:
        if contract.model_id not in self.SUPPORTED_IDS:
            raise ValueError(f"OpenPIFamilyAdapter supports IDs {self.SUPPORTED_IDS}, got {contract.model_id}.")
        self.policy = policy
        self.contract = contract
        self.is_jax = contract.model_id in (14, 15)
        self.hook_runner = None if self.is_jax else ActionHeadHookRunner(policy, contract)

    def sample_noise_bank(self, n_queries: int = 16, seed: int = 613020, device: torch.device | str = "cuda") -> torch.Tensor:
        """Draw N native standard Gaussian initial noise tensors [N, horizon, channels]."""
        gen = torch.Generator(device=device).manual_seed(int(seed))
        return torch.randn(
            (n_queries, self.contract.noise_horizon, self.contract.noise_channels),
            generator=gen,
            device=device,
            dtype=torch.float32,
        )

    @staticmethod
    def clean_estimate(x_t: torch.Tensor, timestep: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """Compute native first-call clean action estimate x_t - t * v_t."""
        t = timestep.float().reshape(-1)[0]
        return x_t.float() - t * velocity.float()

    def capture_first_step(
        self,
        forward_fn: Callable[[], Any],
        noise: torch.Tensor,
        *,
        stop_after_call: int | None = 1,
    ) -> dict[str, Any]:
        """Run one observation with fixed initial noise `noise` and return scored (Q_view, H_first)."""
        q_view = slice_q_scored_view(noise, self.contract)
        if self.is_jax:
            with jax_first_step_sampler(self.policy, self.contract.model_id) as first_fn:
                result = forward_fn(first_fn, noise)
            return {"Q_view": q_view, "H_first": result["H_first"], "Y_first": result.get("Y_first")}

        assert self.hook_runner is not None
        with GaussianOverride(noise[None] if noise.ndim == 2 else noise, self.policy.parameters()):
            rec = self.hook_runner.run_single(forward_fn, stop_after_call=stop_after_call)
        return {
            "Q_view": q_view,
            "H_first": rec["H_first"][0],
            "Y_first": rec["Y_first"][0] if rec.get("Y_first") is not None else None,
            "calls": rec["calls"],
            "depth": rec["depth"],
            "seconds": rec["seconds"],
        }

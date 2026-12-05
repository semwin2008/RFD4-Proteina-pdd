"""Parallel-decoding distillation helpers for the RFD4-Proteina flow model.

The student reuses the released transformer's feature/trunk computation and replaces
its two output projections with parallel linear heads. Each head predicts one
consecutive interval of the teacher's flow trajectory.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rfproteina.model_masks import compute_flow_emit_masks
from rfproteina.flow_matching.product_space_flow_matcher import extract_groups


@dataclass(frozen=True)
class DistillationConfig:
    """Validated schedule and head-count settings."""

    n: int = 60
    l_min: int = 2
    l_max: int = 8
    nfe: int = 5

    def validate(self) -> None:
        if self.n < 1 or self.l_min < 1 or self.l_max < 1 or self.nfe < 1:
            raise ValueError("N, L_min, L_max and NFE must all be positive")
        if self.l_max < self.l_min:
            raise ValueError("L_max must be greater than or equal to L_min")
        if self.n % self.l_min:
            raise ValueError("N must be divisible by L_min")
        if self.n % self.nfe:
            raise ValueError("N must be divisible by NFE")
        if self.l_max > self.n:
            raise ValueError("L_max cannot exceed N")


def _split_head(head: nn.Sequential) -> tuple[nn.Module, nn.Linear]:
    """Extract the shared normalization and projection from an RFD4 output head."""
    if len(head) != 2 or not isinstance(head[-1], nn.Linear):
        raise TypeError("Expected an RFD4 head of the form Sequential(norm, Linear)")
    return deepcopy(head[0]), deepcopy(head[-1])


class ParallelDecodeStudent(nn.Module):
    """RFD4 backbone with L parallel linear velocity heads per flow modality."""

    modes = ("bb_ca", "local_latents")

    def __init__(self, teacher_nn: nn.Module, num_heads: int):
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be positive")
        self.backbone = deepcopy(teacher_nn)
        self.num_heads = int(num_heads)
        self.output_param = dict(teacher_nn.output_param)
        self.head_norms = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        for mode, attr in (("bb_ca", "ca_linear"), ("local_latents", "local_latents_linear")):
            norm, linear = _split_head(getattr(teacher_nn, attr))
            self.head_norms[mode] = norm
            self.heads[mode] = nn.ModuleList(deepcopy(linear) for _ in range(num_heads))

    def forward(self, batch: dict) -> dict[str, list[dict[str, Tensor]]]:
        features = self.backbone({**batch, "_return_distillation_features": True})
        emit = compute_flow_emit_masks(batch)
        result: dict[str, list[dict[str, Tensor]]] = {}
        for mode in self.modes:
            hidden = self.head_norms[mode](features)
            mask = emit[mode][..., None].to(hidden.dtype)
            result[mode] = [{self.output_param[mode]: layer(hidden) * mask} for layer in self.heads[mode]]
        return result

    @torch.no_grad()
    def fused_state_dict(self, schedule: Tensor, nfe: int) -> dict[str, Tensor]:
        """Return a standard RFD4 NN state dict whose heads run in ``nfe`` steps."""
        n = schedule.numel() - 1
        if nfe < 1 or n % nfe:
            raise ValueError(f"N={n} must be divisible by NFE={nfe}")
        width = n // nfe
        if width > self.num_heads:
            raise ValueError(f"N/NFE={width} exceeds the trained head count {self.num_heads}")
        state = {key: value.detach().clone() for key, value in self.backbone.state_dict().items()}
        for mode, attr in (("bb_ca", "ca_linear"), ("local_latents", "local_latents_linear")):
            for key, value in self.head_norms[mode].state_dict().items():
                state[f"{attr}.0.{key}"] = value.detach().clone()
            target = f"{attr}.1."
            # The same fused projection is used at each inference start time. A
            # student invocation predicts width consecutive intervals, so average
            # heads 0..width-1 over the corresponding local block.
            first, last = 0, width
            duration = (schedule[last] - schedule[first]).to(dtype=torch.float32)
            if duration <= 0:
                raise ValueError("Fused schedule blocks must have positive duration")
            weight = torch.zeros_like(self.heads[mode][0].weight, dtype=torch.float32)
            bias = None if self.heads[mode][0].bias is None else torch.zeros_like(
                self.heads[mode][0].bias, dtype=torch.float32
            )
            for index in range(first, last):
                fraction = ((schedule[index + 1] - schedule[index]) / duration).float()
                weight.add_(self.heads[mode][index].weight.float(), alpha=float(fraction))
                if bias is not None:
                    bias.add_(self.heads[mode][index].bias.float(), alpha=float(fraction))
            state[f"{target}weight"] = weight.to(self.heads[mode][0].weight.dtype)
            if bias is not None:
                state[f"{target}bias"] = bias.to(self.heads[mode][0].bias.dtype)
        return state


def _set_time_and_state(batch: dict, states: dict[str, Tensor], times: Tensor) -> dict:
    updated = dict(batch)
    updated["x_t"] = states
    updated["t"] = {mode: times for mode in ParallelDecodeStudent.modes}
    return updated


def distillation_loss(
    student: ParallelDecodeStudent,
    teacher_nn: nn.Module,
    batch: dict,
    schedule: Tensor,
    l_min: int,
    flow_matcher=None,
) -> Tensor:
    """One PD minibatch loss, with per-example start and rollout depth sampling.

    ``batch`` is the usual RFD4 training batch and must contain ``x_t``, ``t`` and
    ``padding_mask``. Teacher calls are no-grad; gradients update the student trunk
    and parallel heads. ``schedule`` contains N+1 monotonically increasing times.
    """
    n = schedule.numel() - 1
    if l_min < 1 or n % l_min:
        raise ValueError("N must be divisible by positive L_min")
    if student.num_heads > n:
        raise ValueError("student head count cannot exceed schedule intervals N")
    device = batch["padding_mask"].device
    times = schedule.to(device=device, dtype=torch.float32)
    # Select only starts with room for all student heads; starts are L_min-aligned.
    starts = torch.arange(0, n - student.num_heads + 1, l_min, device=device)
    if starts.numel() == 0:
        raise ValueError("No valid start time; reduce L_max or L_min")
    batch_size = batch["padding_mask"].shape[0]
    start_idx = starts[torch.randint(starts.numel(), (batch_size,), device=device)]
    depth = torch.randint(student.num_heads, (batch_size,), device=device)
    start_times = times[start_idx]
    states = {mode: value for mode, value in batch["x_t"].items()}
    if flow_matcher is not None and "x_0" in batch and "x_1" in batch:
        emit = compute_flow_emit_masks(batch)
        states = flow_matcher.interpolate(
            x_0=batch["x_0"],
            x_1=batch["x_1"],
            t={mode: start_times for mode in student.modes},
            emit_masks=emit,
            coord_cond_mask=batch.get("coord_cond_mask"),
            groups=extract_groups(batch),
        )
    # Build X_n from the clean/noise pair at the selected parallel-decoding time.
    student_batch = _set_time_and_state(batch, states, start_times)
    emit_masks = compute_flow_emit_masks(student_batch)
    predictions = student(student_batch)
    total = torch.zeros((), device=device, dtype=torch.float32)
    terms = torch.zeros((), device=device, dtype=torch.float32)
    current = {mode: value for mode, value in states.items()}

    for index in range(student.num_heads):
        interval_times = times[start_idx + index]
        with torch.no_grad():
            target = teacher_nn(_set_time_and_state(batch, current, interval_times))
        active = depth.eq(index)
        for mode in student.modes:
            param = student.output_param[mode]
            actual = predictions[mode][index][param].float()
            expected = target[mode][param].float()
            mask = active[:, None, None] & emit_masks[mode][:, :, None]
            squared = (actual - expected).square() * mask
            total = total + squared.sum()
            terms = terms + mask.expand_as(squared).sum()
        dt = (times[start_idx + index + 1] - times[start_idx + index]).to(device)
        for mode in student.modes:
            param = student.output_param[mode]
            current[mode] = current[mode] + dt[:, None, None] * predictions[mode][index][param].detach()

    return total / terms.clamp_min(1)


def export_fused_student(
    student: ParallelDecodeStudent,
    schedule: Tensor,
    nfe: int,
    output_path: str,
) -> None:
    """Write a checkpoint payload consumable by the normal RFD4 inference loader."""
    torch.save({"state_dict": student.fused_state_dict(schedule, nfe), "nfe": nfe}, output_path)

"""Standalone trainer for parallel-decoding RFD4 flow distillation."""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import rootutils
import torch
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
_config_path = os.path.join(os.environ["PROJECT_ROOT"], "configs")

from rfproteina.distillation import DistillationConfig, ParallelDecodeStudent, distillation_loss
from rfproteina.proteina import Proteina
from rfproteina.utils.datasets import assemble_distributed_loader, recursively_instantiate_datasets_and_samplers
from rfproteina.utils.env import load_dotenv
from rfproteina.utils.weights import inference_state_dict

load_dotenv()


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


@hydra.main(version_base=None, config_path=_config_path, config_name="distillation")
def main(cfg: DictConfig) -> None:
    dc = DistillationConfig(
        n=int(cfg.distillation.n),
        l_min=int(cfg.distillation.l_min),
        l_max=int(cfg.distillation.l_max),
        nfe=int(cfg.distillation.nfe),
    )
    dc.validate()
    if not cfg.pretrain_ckpt_path:
        raise ValueError("Set pretrain_ckpt_path to a teacher RFD4-Proteina training checkpoint")
    if not cfg.datasets.train:
        raise ValueError("Set datasets.train to a configured RFD4 training dataset")

    if cfg.hardware.accelerator != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU distillation was requested, but CUDA is unavailable")
    device = torch.device("cpu" if cfg.hardware.accelerator == "cpu" else "cuda")
    checkpoint = torch.load(cfg.pretrain_ckpt_path, map_location="cpu", weights_only=False)
    teacher_state = inference_state_dict(checkpoint, cfg.pretrain_ckpt_path)
    teacher_model = Proteina.load_from_checkpoint(
        cfg.pretrain_ckpt_path,
        strict=True,
        autoencoder_ckpt_path=cfg.autoencoder_ckpt_path,
        load_training_metrics=False,
        weights_only=False,
        map_location="cpu",
    )
    teacher_model.load_state_dict(teacher_state, strict=True)
    teacher_model.to(device).eval()
    teacher_nn = teacher_model.nn
    for parameter in teacher_nn.parameters():
        parameter.requires_grad_(False)

    student = ParallelDecodeStudent(teacher_nn, dc.l_max).to(device).train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=float(cfg.distillation.learning_rate))
    dataset = recursively_instantiate_datasets_and_samplers(cfg.datasets.train)
    loader = assemble_distributed_loader(
        dataset=dataset["dataset"],
        sampler=dataset["sampler"],
        rank=0,
        world_size=1,
        n_examples_per_epoch=None,
        loader_cfg=hydra.utils.instantiate(cfg.dataloaders.train),
    )
    steps = int(cfg.distillation.max_steps)
    schedule = torch.linspace(0.0, 1.0, dc.n + 1, device=device)
    iterator = iter(loader)
    for step in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = _to_device(batch, device)
        teacher_model.fm.corrupt_batch(batch)
        optimizer.zero_grad(set_to_none=True)
        loss = distillation_loss(
            student=student,
            teacher_nn=teacher_nn,
            batch=batch,
            schedule=schedule,
            l_min=dc.l_min,
            flow_matcher=teacher_model.fm,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), float(cfg.distillation.grad_clip_norm))
        optimizer.step()
        if (step + 1) % int(cfg.distillation.log_every) == 0 or step == 0:
            print(f"step={step + 1}/{steps} pd_loss={loss.detach().item():.6g}", flush=True)

    out_dir = Path(cfg.distillation.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    student_file = out_dir / "student.pt"
    torch.save(
        {
            "student_state_dict": student.state_dict(),
            "distillation": OmegaConf.to_container(cfg.distillation, resolve=True),
            "teacher_checkpoint": os.path.abspath(cfg.pretrain_ckpt_path),
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        student_file,
    )

    # Export an ordinary Proteina checkpoint. The stock generator rebuilds its
    # architecture from the teacher hyperparameters and loads this strict state.
    fused = student.fused_state_dict(schedule.cpu(), dc.nfe)
    inference_state = {key: value.detach().cpu().clone() for key, value in teacher_state.items()}
    for key, value in student.backbone.state_dict().items():
        inference_state[f"nn.{key}"] = value.detach().cpu().clone()
    for key, value in fused.items():
        inference_state[f"nn.{key}"] = value.detach().cpu().clone()
    export_file = out_dir / "student-fused-ema.ckpt"
    torch.save(
        {
            "state_dict": inference_state,
            "hyper_parameters": checkpoint.get("hyper_parameters", {}),
            "global_step": steps,
        },
        export_file,
    )
    print(f"Student weights: {student_file}")
    print(f"Fused RFD4 checkpoint (NFE={dc.nfe}): {export_file}")


if __name__ == "__main__":
    main()

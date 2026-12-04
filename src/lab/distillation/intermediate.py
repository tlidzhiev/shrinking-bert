import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import PreTrainedModel, Trainer

from lab.dataset import IGNORE_INDEX

PROJECTIONS_NAME = 'projections.safetensors'


def uniform_layer_map(num_student_layers: int, num_teacher_layers: int) -> list[int]:
    return [(m + 1) * num_teacher_layers // num_student_layers for m in range(num_student_layers)]


def queries_and_keys(
    encoder: PreTrainedModel,
    hidden_states: tuple[torch.Tensor, ...],
    layers: list[int],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    modules: Any = encoder.get_submodule('encoder.layer')
    return [
        (
            modules[i - 1].attention.self.query(hidden_states[i - 1]),
            modules[i - 1].attention.self.key(hidden_states[i - 1]),
        )
        for i in layers
    ]


def attention_log_probs(
    query: torch.Tensor,
    key: torch.Tensor,
    num_heads: int,
    mask: torch.Tensor,
) -> torch.Tensor:
    batch, length, size = query.shape
    head_size = size // num_heads
    query = query.float().view(batch, length, num_heads, head_size).transpose(1, 2)
    key = key.float().view(batch, length, num_heads, head_size).transpose(1, 2)
    scores = query @ key.transpose(-1, -2) / math.sqrt(head_size)
    scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
    return F.log_softmax(scores, dim=-1)


def adaptive_weight(progress: float, bias: float = 0.0) -> float:
    return max(1.0 - math.exp(progress + bias - 1.0), 0.0)


class IntermediateDistillationTrainer(Trainer):
    def __init__(
        self,
        *args,
        teacher: PreTrainedModel,
        temperature: float = 2.0,
        hidden_weight: float = 1.0,
        attention_weight: float = 1.0,
        num_relation_heads: int | None = None,
        adaptive: bool = False,
        adaptive_bias: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        # compute_loss returns the mean over the micro-batch: let the Trainer divide it by the
        # gradient accumulation steps instead of expecting a sum over `num_items_in_batch`.
        self.model_accepts_loss_kwargs = False

        student_config = self.accelerator.unwrap_model(self.model).config
        teacher_config = teacher.config
        self.layer_map = uniform_layer_map(
            student_config.num_hidden_layers, teacher_config.num_hidden_layers
        )
        self.num_relation_heads = num_relation_heads or student_config.num_attention_heads
        for config in (student_config, teacher_config):
            if config.hidden_size % self.num_relation_heads != 0:
                raise ValueError(
                    f'hidden size {config.hidden_size} is not divisible by '
                    f'num_relation_heads={self.num_relation_heads}.'
                )

        self.temperature = temperature
        self.hidden_weight = hidden_weight
        self.attention_weight = attention_weight
        self.adaptive = adaptive
        self.adaptive_bias = adaptive_bias

        self.teacher = teacher.to(self.args.device).eval()
        self.teacher.requires_grad_(False)
        # The teacher is compiled with the student's settings; `self.teacher` stays the plain
        # module, so its layers are still reachable for the queries and keys.
        self.teacher_forward = (
            torch.compile(self.teacher, mode=self.args.torch_compile_mode)
            if self.args.torch_compile
            else self.teacher
        )
        # W_h for the embeddings and the output of every student layer.
        self.projections = nn.ModuleList(
            nn.Linear(student_config.hidden_size, teacher_config.hidden_size)
            for _ in range(student_config.num_hidden_layers + 1)
        ).to(self.args.device)
        self._projections_in_optimizer = False
        self._components: dict[str, list[float | torch.Tensor]] = defaultdict(list)

    def create_optimizer(self, model=None) -> torch.optim.Optimizer:
        optimizer = super().create_optimizer(model)
        in_optimizer = {id(p) for group in optimizer.param_groups for p in group['params']}
        params = list(self.projections.parameters())
        if not any(id(p) in in_optimizer for p in params):
            optimizer.add_param_group({'params': params, 'weight_decay': 0.0})
        return optimizer

    @torch.no_grad()
    def teacher_outputs(self, inputs: dict[str, torch.Tensor]) -> dict[str, Any]:
        model_inputs = {k: v for k, v in inputs.items() if k != 'labels'}
        dtype = torch.bfloat16 if self.args.bf16 else torch.float16
        with torch.autocast(
            device_type=self.args.device.type, dtype=dtype, enabled=self.args.bf16 or self.args.fp16
        ):
            outputs = self.teacher_forward(**model_inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            return {
                'logits': getattr(outputs, 'logits', None),  # None for an encoder without a head
                'hidden': [hidden_states[0], *(hidden_states[t] for t in self.layer_map)],
                'qk': queries_and_keys(self.teacher.base_model, hidden_states, self.layer_map),
            }

    def intermediate_losses(
        self,
        model: nn.Module,
        hidden_states: tuple[torch.Tensor, ...],
        teacher: dict[str, Any],
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = mask.sum()

        hidden_loss = torch.zeros((), device=mask.device)
        for proj, s, t in zip(self.projections, hidden_states, teacher['hidden'], strict=True):
            per_token = (proj(s.float()) - t.float()).pow(2).mean(dim=-1)
            hidden_loss = hidden_loss + (per_token * mask).sum() / num_tokens

        encoder = self.accelerator.unwrap_model(model).base_model
        student_qk = queries_and_keys(encoder, hidden_states, list(range(1, len(hidden_states))))
        attention_loss = torch.zeros((), device=mask.device)
        for (s_q, s_k), (t_q, t_k) in zip(student_qk, teacher['qk'], strict=True):
            s_log = attention_log_probs(s_q, s_k, self.num_relation_heads, mask)
            t_log = attention_log_probs(t_q, t_k, self.num_relation_heads, mask)
            kl = F.kl_div(s_log, t_log, log_target=True, reduction='none').sum(dim=-1)
            attention_loss = attention_loss + (kl * mask[:, None, :]).sum() / (
                num_tokens * self.num_relation_heads
            )
        return hidden_loss, attention_loss

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        if not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

        outputs = model(**inputs, output_hidden_states=True)
        teacher = self.teacher_outputs(inputs)

        hard_loss = outputs.loss
        labeled = inputs['labels'] != IGNORE_INDEX
        soft_loss = F.kl_div(
            input=F.log_softmax(outputs.logits[labeled].float() / self.temperature, dim=-1),
            target=F.log_softmax(teacher['logits'][labeled].float() / self.temperature, dim=-1),
            log_target=True,
            reduction='batchmean',
        )
        hidden_loss, attention_loss = self.intermediate_losses(
            model=model,
            hidden_states=outputs.hidden_states,
            teacher=teacher,
            mask=inputs['attention_mask'].bool(),
        )

        if self.adaptive:
            theta = adaptive_weight(
                progress=self.state.global_step / self.state.max_steps, bias=self.adaptive_bias
            )
            w_hard, w_soft, w_inter = 1.0 - theta, theta, theta
            self._components['theta'].append(theta)
        else:
            w_hard = w_soft = w_inter = 1.0

        loss = (
            w_hard * hard_loss
            + w_soft * self.temperature**2 * soft_loss
            + w_inter * (self.hidden_weight * hidden_loss + self.attention_weight * attention_loss)
        )

        for name, value in (
            ('loss_hard', hard_loss),
            ('loss_soft', soft_loss),
            ('loss_hidden', hidden_loss),
            ('loss_attention', attention_loss),
        ):
            self._components[name].append(value.detach())

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if 'loss' in logs:
            for name, values in self._components.items():
                if values:
                    logs[name] = sum(float(v) for v in values) / len(values)
            self._components.clear()
        super().log(logs, start_time)

    def _save(self, output_dir: str | None = None, state_dict: dict | None = None) -> None:
        super()._save(output_dir, state_dict)
        if self.args.should_save:
            target = Path(output_dir if output_dir is not None else str(self.args.output_dir))
            save_file(self.projections.state_dict(), target / PROJECTIONS_NAME)

    def _load_from_checkpoint(
        self,
        resume_from_checkpoint: str,
        model: nn.Module | None = None,
    ) -> None:
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        path = Path(resume_from_checkpoint) / PROJECTIONS_NAME
        if path.exists():
            self.projections.load_state_dict(load_file(path, device=str(self.args.device)))

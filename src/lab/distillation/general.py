from typing import Any, cast

import torch
from torch import nn

from .intermediate import IntermediateDistillationTrainer


class GeneralDistillationTrainer(IntermediateDistillationTrainer):
    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        outputs = model(**inputs, output_hidden_states=True)
        teacher = self.teacher_outputs(inputs)
        hidden_loss, attention_loss = self.intermediate_losses(
            model=model,
            hidden_states=outputs.hidden_states,
            teacher=teacher,
            mask=inputs['attention_mask'].bool(),
        )
        loss = self.hidden_weight * hidden_loss + self.attention_weight * attention_loss

        if model.training:
            self._components['loss_hidden'].append(hidden_loss.detach())
            self._components['loss_attention'].append(attention_loss.detach())

        return (loss, outputs) if return_outputs else loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        # There are no labels, so the default prediction_step would not compute the loss.
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            loss = cast(torch.Tensor, self.compute_loss(model, inputs))
        return loss.detach(), None, None

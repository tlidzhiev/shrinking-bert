from collections.abc import Callable
from typing import Any

import torch
from datasets import Dataset
from torch import nn
from transformers import PreTrainedModel

WORD_EMBEDDINGS = 'embeddings.word_embeddings'


def estimate_embedding_fisher(
    model: PreTrainedModel,
    dataset: Dataset,
    collator: Callable[[list[dict[str, Any]]], dict[str, torch.Tensor]],
    num_samples: int = 1000,
    device: str | torch.device = 'cpu',
    seed: int = 42,
) -> torch.Tensor:
    embedding = model.base_model.get_submodule(WORD_EMBEDDINGS)
    if not isinstance(embedding, nn.Embedding):
        raise TypeError(f'{WORD_EMBEDDINGS} is {type(embedding).__name__}, expected nn.Embedding.')
    weight = embedding.weight

    requires_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    model.requires_grad_(False)
    weight.requires_grad_(True)

    model.to(device).eval()
    fisher = torch.zeros(weight.shape[0], device=device)

    generator = torch.Generator().manual_seed(seed)
    count = min(num_samples, len(dataset))
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    for index in indices:
        batch = collator([dataset[index]])
        batch = {key: value.to(device) for key, value in batch.items()}
        model.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        fisher += weight.grad.pow(2).sum(dim=1)  # ty:ignore[missing-union-attribute]

    model.zero_grad(set_to_none=True)
    for name, p in model.named_parameters():
        p.requires_grad_(requires_grad[name])
    model.to('cpu')
    return fisher.cpu() / count

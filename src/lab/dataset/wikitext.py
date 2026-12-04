from itertools import chain
from typing import cast

import torch
from datasets import DatasetDict, Features, Sequence, Value, load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from lab.utils.compat import patch_datasets_pickler

# The raw WikiText splits numbers and hyphenated words with '@' markers: '1 @,@ 000', 'state @-@ of'.
WIKITEXT_MARKERS = {' @-@ ': '-', ' @,@ ': ',', ' @.@ ': '.'}


def is_paragraph(line: str) -> bool:
    line = line.strip()
    return bool(line) and not (line.startswith('=') and line.endswith('='))


def clean_paragraph(line: str) -> str:
    for marker, replacement in WIKITEXT_MARKERS.items():
        line = line.replace(marker, replacement)
    return line.strip()


def tokenize_paragraphs(batch: dict, tokenizer: PreTrainedTokenizerBase) -> dict:
    texts = [clean_paragraph(line) for line in batch['text'] if is_paragraph(line)]
    # verbose=False: paragraphs are longer than model_max_length, they are chunked afterwards.
    encoding = tokenizer(texts, add_special_tokens=False, verbose=False)
    return {'input_ids': encoding['input_ids']}


def group_into_chunks(batch: dict, cls_id: int, sep_id: int, max_length: int) -> dict:
    body = max_length - 2
    ids = list(chain.from_iterable(batch['input_ids']))
    end = len(ids) // body * body  # the remainder of the batch is dropped
    return {'input_ids': [[cls_id, *ids[i : i + body], sep_id] for i in range(0, end, body)]}


def get_wikitext_datasets(
    name: str = 'Salesforce/wikitext',
    subset: str = 'wikitext-103-raw-v1',
    tokenizer: str = 'bert-base-cased',
    max_length: int = 128,
    max_samples: int | None = None,
    num_proc: int | None = None,
) -> DatasetDict:

    patch_datasets_pickler()
    _tokenizer = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(tokenizer))
    dataset = cast(DatasetDict, load_dataset(name, subset))
    if max_samples is not None:
        dataset = DatasetDict(
            {
                split: data.select(range(min(max_samples, len(data))))
                for split, data in dataset.items()
            }
        )
    dataset = dataset.map(
        tokenize_paragraphs,
        fn_kwargs={'tokenizer': _tokenizer},
        batched=True,
        remove_columns=['text'],
        num_proc=num_proc,
        desc='Tokenizing WikiText',
    )
    return dataset.map(
        group_into_chunks,
        fn_kwargs={
            'cls_id': _tokenizer.cls_token_id,
            'sep_id': _tokenizer.sep_token_id,
            'max_length': max_length,
        },
        batched=True,
        batch_size=1000,
        features=Features({'input_ids': Sequence(Value('int32'))}),
        num_proc=num_proc,
        desc=f'Grouping into chunks of {max_length} tokens',
    )


def collate_chunks(features: list[dict]) -> dict[str, torch.Tensor]:
    input_ids = torch.tensor([f['input_ids'] for f in features], dtype=torch.long)
    return {'input_ids': input_ids, 'attention_mask': torch.ones_like(input_ids)}

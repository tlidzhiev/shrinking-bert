from functools import partial
from typing import Any, cast

import hydra
from omegaconf import DictConfig, OmegaConf
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from lab.dataset import get_tokenized_datasets
from lab.distillation import (
    DataCollatorWithTeacherLogits,
    DistillationTrainer,
    IntermediateDistillationTrainer,
    add_teacher_logits,
)
from lab.logger.cometml import log_final_model, setup_comet
from lab.metrics import compute_metrics
from lab.model import estimate_embedding_fisher, get_model, load_ner_model
from lab.utils.init import setup_saving_and_logging
from lab.utils.io import get_root


@hydra.main(
    version_base='1.3',
    config_path=str(get_root() / 'src/lab/configs'),
    config_name='train',
)
def main(config: DictConfig) -> None:
    """
    Main script for training.

    Parameters
    ----------
    config : DictConfig
        Hydra experiment config.
    """
    set_seed(config.training_args.seed)

    logger = setup_saving_and_logging(config)
    setup_comet(config, logger)

    logger.info(f'Config:\n{OmegaConf.to_yaml(config, resolve=True)}')

    # With the intermediate layers the teacher runs online, otherwise its logits are precomputed.
    intermediate = config.distillation.enabled and config.distillation.get('intermediate', False)
    training_args = TrainingArguments(**config.training_args)
    if config.distillation.enabled and not intermediate:
        # The 'teacher_logits' column is not a model input, so the Trainer would drop it.
        training_args.remove_unused_columns = False
    logger.info(f'Device: {training_args.device}')

    datasets = get_tokenized_datasets(**config.dataset)
    logger.info(f'Datasets:\n{datasets}')

    tokenizer = AutoTokenizer.from_pretrained(config.dataset.tokenizer)
    data_collator = DataCollatorWithTeacherLogits(tokenizer, pad_to_multiple_of=8)  # ty:ignore[invalid-argument-type]

    teacher = None
    if config.distillation.enabled:
        teacher_path = get_root() / config.distillation.teacher_path
        teacher = load_ner_model(str(teacher_path))
        logger.info(f'Teacher: {teacher.num_parameters() / 1e6:.2f}M parameters')
        if not intermediate:
            datasets['train'] = add_teacher_logits(
                dataset=datasets['train'],
                teacher=teacher,
                teacher_path=teacher_path,
                collator=data_collator,
                batch_size=config.distillation.precompute_batch_size,
                device=training_args.device,
            )
            teacher = None  # the teacher is not needed during training

    model_args = cast(dict[str, Any], OmegaConf.to_container(config.model, resolve=True))
    fisher_samples = model_args.pop('fisher_samples', None)
    embedding_importance = None
    if model_args.get('init_from') is not None:
        model_args['init_from'] = str(get_root() / model_args['init_from'])
    if fisher_samples is not None:
        if model_args.get('init_from') is None or model_args.get('embedding_rank') is None:
            raise ValueError('model.fisher_samples needs model.init_from and model.embedding_rank.')
        logger.info(f'Estimating the token Fisher information on {fisher_samples} examples')
        embedding_importance = estimate_embedding_fisher(
            model=load_ner_model(model_args['init_from']),
            dataset=datasets['train'],
            collator=data_collator,
            num_samples=fisher_samples,
            device=training_args.device,
            seed=config.training_args.seed,
        )

    model = get_model(**model_args, embedding_importance=embedding_importance)
    logger.info(
        f'Model:\n{model}\n'
        f'Parameters: {model.num_parameters() / 1e6:.2f}M total, '
        f'{model.num_parameters(exclude_embeddings=True) / 1e6:.2f}M non-embedding'
    )

    if intermediate:
        trainer_cls = partial(
            IntermediateDistillationTrainer,
            teacher=teacher,
            temperature=config.distillation.temperature,
            hidden_weight=config.distillation.hidden_weight,
            attention_weight=config.distillation.attention_weight,
            num_relation_heads=config.distillation.num_relation_heads,
            adaptive=config.distillation.adaptive,
            adaptive_bias=config.distillation.adaptive_bias,
        )
    elif config.distillation.enabled:
        trainer_cls = partial(DistillationTrainer, temperature=config.distillation.temperature)
    else:
        trainer_cls = Trainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=datasets['train'],
        eval_dataset=datasets['validation'],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    if config.resume_from_checkpoint is None:
        trainer.evaluate()

    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)

    trainer.save_model()
    trainer.save_state()

    test_metrics = trainer.evaluate(
        eval_dataset=datasets['test'],  # ty:ignore[invalid-argument-type]
        metric_key_prefix='test',
    )
    trainer.log_metrics('test', test_metrics)
    trainer.save_metrics('test', test_metrics)

    log_final_model(training_args.output_dir, config.writer.run_name, logger)  # ty:ignore[invalid-argument-type]


if __name__ == '__main__':
    main()

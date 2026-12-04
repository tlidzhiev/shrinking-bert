from typing import Any, cast

import hydra
from omegaconf import DictConfig, OmegaConf
from transformers import AutoConfig, AutoModel, AutoTokenizer, TrainingArguments, set_seed

from lab.dataset import collate_chunks, get_wikitext_datasets
from lab.distillation import GeneralDistillationTrainer
from lab.logger.cometml import log_final_model, setup_comet
from lab.utils.init import setup_saving_and_logging
from lab.utils.io import get_root


@hydra.main(
    version_base='1.3',
    config_path=str(get_root() / 'src/lab/configs'),
    config_name='general_distill',
)
def main(config: DictConfig) -> None:
    """
    Main script for general distillation.

    Parameters
    ----------
    config : DictConfig
        Hydra experiment config.
    """
    set_seed(config.training_args.seed)

    logger = setup_saving_and_logging(config)
    setup_comet(config, logger)

    logger.info(f'Config:\n{OmegaConf.to_yaml(config, resolve=True)}')

    training_args = TrainingArguments(**config.training_args)
    logger.info(f'Device: {training_args.device}')

    datasets = get_wikitext_datasets(**config.dataset)
    logger.info(f'Datasets:\n{datasets}')

    tokenizer = AutoTokenizer.from_pretrained(config.dataset.tokenizer)

    teacher = AutoModel.from_pretrained(config.distillation.teacher, add_pooling_layer=False)
    logger.info(f'Teacher: {teacher.num_parameters() / 1e6:.2f}M parameters')

    overrides = cast(dict[str, Any], OmegaConf.to_container(config.model.config_overrides))
    student_config = AutoConfig.from_pretrained(config.model.name, **overrides)
    if student_config.vocab_size != teacher.config.vocab_size:
        raise ValueError('The student and the teacher must share the vocabulary.')
    student = AutoModel.from_config(student_config, add_pooling_layer=False)
    logger.info(
        f'Student:\n{student}\n'
        f'Parameters: {student.num_parameters() / 1e6:.2f}M total, '
        f'{student.num_parameters(exclude_embeddings=True) / 1e6:.2f}M non-embedding'
    )

    trainer = GeneralDistillationTrainer(
        model=student,
        teacher=teacher,
        hidden_weight=config.distillation.hidden_weight,
        attention_weight=config.distillation.attention_weight,
        num_relation_heads=config.distillation.num_relation_heads,
        args=training_args,
        train_dataset=datasets['train'],
        eval_dataset=datasets['validation'],
        processing_class=tokenizer,
        data_collator=collate_chunks,
    )

    if config.resume_from_checkpoint is None:
        trainer.evaluate()

    trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)

    trainer.save_model()
    trainer.save_state()
    logger.info(f'General student saved to {training_args.output_dir}')

    log_final_model(training_args.output_dir, config.writer.run_name, logger)  # ty:ignore[invalid-argument-type]


if __name__ == '__main__':
    main()

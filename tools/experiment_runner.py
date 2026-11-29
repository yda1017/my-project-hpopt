import argparse
import copy
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from mmengine.config import Config, ConfigDict


# --------------------------------------------------
# Path configuration
# --------------------------------------------------

WORKSPACE_DIR = Path('/workspace')
MMPRETRAIN_DIR = Path('/mmpretrain')

BASE_CONFIG = WORKSPACE_DIR / 'myconfigs/resnet18_voc2007_multilabel.py'
EXPERIMENTS_DIR = WORKSPACE_DIR / 'experiments'
TRAIN_SCRIPT = MMPRETRAIN_DIR / 'tools/train.py'


# --------------------------------------------------
# Experiment management
# --------------------------------------------------

def create_experiment_dir():
    """Create a unique experiment directory."""

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    existing_ids = []

    for path in EXPERIMENTS_DIR.glob('experiment_*'):
        match = re.fullmatch(r'experiment_(\d+)', path.name)

        if match:
            existing_ids.append(int(match.group(1)))

    next_id = max(existing_ids, default=0) + 1

    experiment_id = f'experiment_{next_id:04d}'
    experiment_dir = EXPERIMENTS_DIR / experiment_id

    experiment_dir.mkdir(parents=True)

    return experiment_id, experiment_dir


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate_args(args):
    """Validate hyperparameter combinations."""

    if args.max_epochs is not None and args.max_epochs < 1:
        raise ValueError('max_epochs must be >= 1.')

    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError('batch_size must be >= 1.')

    if args.optimizer_type != 'SGD' and args.momentum is not None:
        raise ValueError(
            'momentum can only be specified when optimizer is SGD.'
        )

    if args.focal_gamma is not None or args.focal_alpha is not None:
        if args.loss_type != 'FocalLoss':
            raise ValueError(
                'focal_gamma and focal_alpha require --loss-type FocalLoss.'
            )

    if args.label_smooth_val is not None:
        if args.loss_type != 'LabelSmoothLoss':
            raise ValueError(
                'label_smooth_val requires --loss-type LabelSmoothLoss.'
            )

        if not 0.0 <= args.label_smooth_val < 1.0:
            raise ValueError(
                'label_smooth_val must be in [0, 1).'
            )

    asymmetric_params = [
        args.asymmetric_gamma_pos,
        args.asymmetric_gamma_neg,
        args.asymmetric_clip
    ]

    if any(value is not None for value in asymmetric_params):
        if args.loss_type != 'AsymmetricLoss':
            raise ValueError(
                'Asymmetric parameters require --loss-type AsymmetricLoss.'
            )

    if args.focal_gamma is not None and args.focal_gamma < 0:
        raise ValueError('focal_gamma must be >= 0.')

    if args.focal_alpha is not None:
        if not 0.0 <= args.focal_alpha <= 1.0:
            raise ValueError('focal_alpha must be between 0 and 1.')

    if args.asymmetric_gamma_pos is not None:
        if args.asymmetric_gamma_pos < 0:
            raise ValueError('asymmetric_gamma_pos must be >= 0.')

    if args.asymmetric_gamma_neg is not None:
        if args.asymmetric_gamma_neg < 0:
            raise ValueError('asymmetric_gamma_neg must be >= 0.')

    if args.asymmetric_clip is not None:
        if not 0.0 <= args.asymmetric_clip < 1.0:
            raise ValueError('asymmetric_clip must be in [0, 1).')

    # Data augmentation validation

    augmentation_params = {
        'augmentation_random_resized_crop': [
            args.crop_ratio_min
        ],
        'augmentation_random_flip': [
            args.flip_prob
        ],
        'augmentation_color_jitter': [
            args.color_jitter_prob,
            args.color_jitter_strength
        ],
        'augmentation_random_erasing': [
            args.erase_prob,
            args.erase_ratio
        ],
        'augmentation_rand_augment': [
            args.rand_augment_num_ops,
            args.rand_augment_magnitude
        ]
    }

    for augmentation_name, parameters in augmentation_params.items():
        enabled = getattr(args, augmentation_name)

        if enabled and any(value is None for value in parameters):
            raise ValueError(
                f'{augmentation_name} is enabled, '
                'but required parameters are missing.'
            )

        if not enabled and any(value is not None for value in parameters):
            raise ValueError(
                f'{augmentation_name} is disabled, '
                'but its parameters were specified.'
            )

    if args.crop_ratio_min is not None:
        if not 0.0 < args.crop_ratio_min <= 1.0:
            raise ValueError(
                'crop_ratio_min must be in (0, 1].'
            )

    if args.flip_prob is not None:
        if not 0.0 <= args.flip_prob <= 1.0:
            raise ValueError(
                'flip_prob must be in [0, 1].'
            )

    if args.color_jitter_prob is not None:
        if not 0.0 <= args.color_jitter_prob <= 1.0:
            raise ValueError(
                'color_jitter_prob must be in [0, 1].'
            )

    if args.color_jitter_strength is not None:
        if not 0.0 <= args.color_jitter_strength <= 1.0:
            raise ValueError(
                'color_jitter_strength must be in [0, 1].'
            )

    if args.erase_prob is not None:
        if not 0.0 <= args.erase_prob <= 1.0:
            raise ValueError(
                'erase_prob must be in [0, 1].'
            )

    if args.erase_ratio is not None:
        if not 0.02 <= args.erase_ratio <= 1.0:
            raise ValueError(
                'erase_ratio must be in [0.02, 1.0].'
            )

    if args.rand_augment_num_ops is not None:
        if args.rand_augment_num_ops < 1:
            raise ValueError(
                'rand_augment_num_ops must be >= 1.'
            )

    if args.rand_augment_magnitude is not None:
        if args.rand_augment_magnitude < 0:
            raise ValueError(
                'rand_augment_magnitude must be >= 0.'
            )

    # Scheduler validation
    scheduler_params = {
        'scheduler_gamma': args.scheduler_gamma,
        'scheduler_milestones': args.scheduler_milestones,
        'scheduler_step_size': args.scheduler_step_size,
        'scheduler_t_max': args.scheduler_t_max,
        'scheduler_eta_min': args.scheduler_eta_min
    }

    if args.scheduler_type is None:
        if any(value is not None for value in scheduler_params.values()):
            raise ValueError(
                'Scheduler parameters require --scheduler-type.'
            )

    else:
        scheduler_type = args.scheduler_type

        allowed_params = {
            'MultiStepLR': {
                'scheduler_gamma',
                'scheduler_milestones'
            },
            'StepLR': {
                'scheduler_gamma',
                'scheduler_step_size'
            },
            'CosineAnnealingLR': {
                'scheduler_t_max',
                'scheduler_eta_min'
            },
            'ExponentialLR': {
                'scheduler_gamma'
            }
        }

        required_params = {
            'MultiStepLR': {'scheduler_milestones'},
            'StepLR': {'scheduler_step_size'},
            'CosineAnnealingLR': set(),
            'ExponentialLR': set()
        }

        active_params = {
            key for key, value in scheduler_params.items()
            if value is not None
        }

        unexpected = active_params - allowed_params[scheduler_type]

        if unexpected:
            raise ValueError(
                f'Unexpected parameters for {scheduler_type}: '
                f'{sorted(unexpected)}'
            )

        missing = required_params[scheduler_type] - active_params

        if missing:
            raise ValueError(
                f'Missing parameters for {scheduler_type}: '
                f'{sorted(missing)}'
            )

    # Numeric range validation
    if args.scheduler_gamma is not None:
        if not 0.0 < args.scheduler_gamma <= 1.0:
            raise ValueError(
                'scheduler_gamma must be in (0, 1].'
            )

    if args.scheduler_milestones is not None:
        if any(value < 1 for value in args.scheduler_milestones):
            raise ValueError(
                'All scheduler_milestones must be >= 1.'
            )

        if len(set(args.scheduler_milestones)) != len(
            args.scheduler_milestones
        ):
            raise ValueError(
                'scheduler_milestones must not contain duplicates.'
            )

    if args.scheduler_step_size is not None:
        if args.scheduler_step_size < 1:
            raise ValueError(
                'scheduler_step_size must be >= 1.'
            )

    if args.scheduler_t_max is not None:
        if args.scheduler_t_max < 1:
            raise ValueError(
                'scheduler_t_max must be >= 1.'
            )

    if args.scheduler_eta_min is not None:
        if args.scheduler_eta_min < 0:
            raise ValueError(
                'scheduler_eta_min must be >= 0.'
            )


# --------------------------------------------------
# Scheduler configuration
# --------------------------------------------------

def update_scheduler(cfg, args):
    """Generate scheduler configuration."""

    if args.scheduler_type is None:
        # Preserve the base scheduler when no type is specified.
        if args.max_epochs is not None:
            schedulers = cfg.param_scheduler

            if isinstance(schedulers, dict):
                schedulers = [schedulers]

            for scheduler in schedulers:
                if scheduler.type != 'MultiStepLR':
                    continue

                if not scheduler.get('by_epoch', True):
                    continue

                milestones = sorted(set([
                    int(args.max_epochs * 0.5),
                    int(args.max_epochs * 0.75)
                ]))

                scheduler.milestones = [
                    value for value in milestones
                    if 0 < value < args.max_epochs
                ]

        return

    scheduler_type = args.scheduler_type

    if scheduler_type == 'MultiStepLR':
        milestones = args.scheduler_milestones

        if args.max_epochs is not None:
            if any(value >= args.max_epochs for value in milestones):
                raise ValueError(
                    'All milestones must be smaller than max_epochs.'
                )

        scheduler_cfg = {
            'type': 'MultiStepLR',
            'by_epoch': True,
            'milestones': sorted(milestones),
            'gamma': (
                args.scheduler_gamma
                if args.scheduler_gamma is not None
                else 0.1
            )
        }

    elif scheduler_type == 'StepLR':
        step_size = args.scheduler_step_size

        if args.max_epochs is not None and step_size >= args.max_epochs:
            raise ValueError(
                'scheduler_step_size must be smaller than max_epochs.'
            )

        scheduler_cfg = {
            'type': 'StepLR',
            'by_epoch': True,
            'step_size': step_size,
            'gamma': (
                args.scheduler_gamma
                if args.scheduler_gamma is not None
                else 0.1
            )
        }

    elif scheduler_type == 'CosineAnnealingLR':
        t_max = (
            args.scheduler_t_max
            if args.scheduler_t_max is not None
            else args.max_epochs
        )

        if t_max is None:
            t_max = cfg.train_cfg.max_epochs

        if args.max_epochs is not None and t_max > args.max_epochs:
            raise ValueError(
                'scheduler_t_max must be <= max_epochs.'
            )

        scheduler_cfg = {
            'type': 'CosineAnnealingLR',
            'by_epoch': True,
            'T_max': t_max,
            'eta_min': (
                args.scheduler_eta_min
                if args.scheduler_eta_min is not None
                else 0.0
            )
        }

    elif scheduler_type == 'ExponentialLR':
        scheduler_cfg = {
            'type': 'ExponentialLR',
            'by_epoch': True,
            'gamma': (
                args.scheduler_gamma
                if args.scheduler_gamma is not None
                else 0.95
            )
        }

    else:
        raise ValueError(
            f'Unsupported scheduler type: {scheduler_type}'
        )

    cfg.param_scheduler = [scheduler_cfg]


# --------------------------------------------------
# Config generation
# --------------------------------------------------

def generate_optimizer_config(cfg, args):
    """Generate optimizer configuration."""

    original_cfg = copy.deepcopy(dict(cfg.optim_wrapper.optimizer))

    optimizer_type = args.optimizer_type or original_cfg['type']

    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else original_cfg.get('lr', 0.01)
    )

    weight_decay = (
        args.weight_decay
        if args.weight_decay is not None
        else original_cfg.get('weight_decay', 0.0)
    )

    optimizer_cfg = {
        'type': optimizer_type,
        'lr': learning_rate,
        'weight_decay': weight_decay
    }

    if optimizer_type == 'SGD':
        momentum = (
            args.momentum
            if args.momentum is not None
            else original_cfg.get('momentum', 0.9)
        )
        optimizer_cfg['momentum'] = momentum

    cfg.optim_wrapper.optimizer = optimizer_cfg


def generate_loss_config(cfg, args):
    """Generate classification loss configuration."""

    if args.loss_type is None:
        if args.loss_weight is not None:
            cfg.model.head.loss.loss_weight = args.loss_weight
        return

    loss_weight = (
        args.loss_weight
        if args.loss_weight is not None
        else 1.0
    )

    if args.loss_type == 'CrossEntropyLoss':
        loss_cfg = {
            'type': 'CrossEntropyLoss',
            'use_sigmoid': True,
            'use_soft': False,
            'reduction': 'mean',
            'loss_weight': loss_weight
        }

    elif args.loss_type == 'LabelSmoothLoss':
        loss_cfg = {
            'type': 'LabelSmoothLoss',
            'label_smooth_val': (
                args.label_smooth_val
                if args.label_smooth_val is not None
                else 0.1
            ),
            'num_classes': cfg.model.head.num_classes,
            'mode': 'multi_label',
            'use_sigmoid': True,
            'reduction': 'mean',
            'loss_weight': loss_weight
        }
    
    elif args.loss_type == 'FocalLoss':
        loss_cfg = {
            'type': 'FocalLoss',
            'gamma': (
                args.focal_gamma
                if args.focal_gamma is not None
                else 2.0
            ),
            'alpha': (
                args.focal_alpha
                if args.focal_alpha is not None
                else 0.25
            ),
            'reduction': 'mean',
            'loss_weight': loss_weight
        }

    elif args.loss_type == 'AsymmetricLoss':
        loss_cfg = {
            'type': 'AsymmetricLoss',
            'gamma_pos': (
                args.asymmetric_gamma_pos
                if args.asymmetric_gamma_pos is not None
                else 0.0
            ),
            'gamma_neg': (
                args.asymmetric_gamma_neg
                if args.asymmetric_gamma_neg is not None
                else 4.0
            ),
            'clip': (
                args.asymmetric_clip
                if args.asymmetric_clip is not None
                else 0.05
            ),
            'reduction': 'mean',
            'loss_weight': loss_weight,
            'use_sigmoid': True
        }

    else:
        raise ValueError(f'Unsupported loss type: {args.loss_type}')

    cfg.model.head.loss = loss_cfg

# --------------------------------------------------
# Data augmentation configuration
# --------------------------------------------------

def generate_augmentation_config(cfg, args):
    """Generate the training augmentation pipeline from HPO parameters."""

    pipeline = copy.deepcopy(
        cfg.train_dataloader.dataset.pipeline
    )

    # Find required pipeline positions
    resize_index = next(
        (
            i for i, transform in enumerate(pipeline)
            if transform.type == 'Resize'
        ),
        None
    )

    pack_index = next(
        (
            i for i, transform in enumerate(pipeline)
            if transform.type == 'PackInputs'
        ),
        None
    )

    if resize_index is None:
        raise ValueError('Resize was not found in train pipeline.')

    if pack_index is None:
        raise ValueError('PackInputs was not found in train pipeline.')

    # RandomResizedCrop replaces the standard Resize
    if args.augmentation_random_resized_crop:
        pipeline[resize_index] = ConfigDict({
            'type': 'RandomResizedCrop',
            'scale': 224,
            'crop_ratio_range': (
                args.crop_ratio_min,
                1.0
            )
        })

    # Insert other augmentations before PackInputs
    additions = []

    # RandomFlip
    if args.augmentation_random_flip:
        additions.append(ConfigDict({
            'type': 'RandomFlip',
            'prob': args.flip_prob,
            'direction': 'horizontal'
        }))

    # ColorJitter
    if args.augmentation_color_jitter:
        strength = args.color_jitter_strength

        additions.append(ConfigDict({
            'type': 'RandomApply',
            'prob': args.color_jitter_prob,
            'transforms': [
                ConfigDict({
                    'type': 'ColorJitter',
                    'brightness': strength,
                    'contrast': strength,
                    'saturation': strength,
                    'hue': 0.0
                })
            ]
        }))

    # RandAugment
    if args.augmentation_rand_augment:
        additions.append(ConfigDict({
            'type': 'RandAugment',
            'policies': 'timm_increasing',
            'num_policies': args.rand_augment_num_ops,
            'magnitude_level': args.rand_augment_magnitude
        }))

    # RandomErasing
    if args.augmentation_random_erasing:
        additions.append(ConfigDict({
            'type': 'RandomErasing',
            'erase_prob': args.erase_prob,
            'min_area_ratio': 0.02,
            'max_area_ratio': args.erase_ratio
        }))

    # Recalculate PackInputs position after possible replacement
    pack_index = next(
        i for i, transform in enumerate(pipeline)
        if transform.type == 'PackInputs'
    )

    pipeline[pack_index:pack_index] = additions

    cfg.train_dataloader.dataset.pipeline = pipeline


def generate_config(args, experiment_dir):
    """Generate an experiment-specific MMPretrain config."""

    cfg = Config.fromfile(str(BASE_CONFIG))

    # Optimizer
    generate_optimizer_config(cfg, args)

    # Loss
    generate_loss_config(cfg, args)

    # Training epochs
    if args.max_epochs is not None:
        cfg.train_cfg.max_epochs = args.max_epochs

    update_scheduler(cfg, args)

    # Data Augmentation
    generate_augmentation_config(cfg, args)

    # Training DataLoader
    if args.batch_size is not None:
        cfg.train_dataloader.batch_size = args.batch_size

    # Random seed
    if args.seed is not None:
        cfg.randomness = dict(
            seed=args.seed,
            deterministic=False
        )

    # Experiment output directory
    work_dir = experiment_dir / 'work_dir'
    work_dir.mkdir(parents=True, exist_ok=True)

    cfg.work_dir = str(work_dir)

    # Save generated config
    config_path = experiment_dir / 'config.py'
    cfg.dump(str(config_path))

    return cfg, config_path


# --------------------------------------------------
# Training
# --------------------------------------------------

def run_training(config_path, log_path):
    """Execute MMPretrain training."""

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        str(config_path)
    ]

    print('\nTraining command:')
    print(' '.join(command))
    print()

    start_time = time.time()

    with open(log_path, 'w', encoding='utf-8') as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(MMPRETRAIN_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            print(line, end='', flush=True)
            log_file.write(line)
            log_file.flush()

        return_code = process.wait()

    duration = time.time() - start_time

    return return_code, duration


# --------------------------------------------------
# Metrics collection
# --------------------------------------------------

def collect_metrics(log_path):
    """Extract metrics from MMEngine training logs."""

    text = log_path.read_text(
        encoding='utf-8',
        errors='replace'
    )

    map_values = [
        float(value)
        for value in re.findall(
            r'multi-label/mAP:\s*([0-9.eE+-]+)',
            text
        )
    ]

    val_loss_values = [
        float(value)
        for value in re.findall(
            r'\bval_loss:\s*([0-9.eE+-]+)',
            text
        )
    ]

    train_loss_values = [
        float(value)
        for value in re.findall(
            r'Epoch\(train\).*?\bloss:\s*([0-9.eE+-]+)',
            text
        )
    ]

    return {
        'best_val_mAP': max(map_values) if map_values else None,
        'last_val_mAP': map_values[-1] if map_values else None,
        'best_val_loss': min(val_loss_values) if val_loss_values else None,
        'last_val_loss': (
            val_loss_values[-1] if val_loss_values else None
        ),
        'last_train_loss': (
            train_loss_values[-1] if train_loss_values else None
        ),
        'num_validation_records': len(map_values),
        'num_training_records': len(train_loss_values)
    }


def get_augmentation_config(cfg):
    """Extract actual training augmentation configuration."""

    pipeline = cfg.train_dataloader.dataset.pipeline

    # Initialize all augmentation states as disabled.
    augmentation = {
        'random_resized_crop': {
            'enabled': False
        },
        'random_flip': {
            'enabled': False
        },
        'color_jitter': {
            'enabled': False
        },
        'random_erasing': {
            'enabled': False
        },
        'rand_augment': {
            'enabled': False
        }
    }

    for transform in pipeline:
        transform_type = transform.type

        if transform_type == 'RandomResizedCrop':
            augmentation['random_resized_crop'] = {
                'enabled': True,
                'scale': transform.scale,
                'crop_ratio_range': transform.get(
                    'crop_ratio_range',
                    (0.08, 1.0)
                )
            }

        elif transform_type == 'RandomFlip':
            augmentation['random_flip'] = {
                'enabled': True,
                'prob': transform.prob,
                'direction': transform.direction
            }

        elif transform_type == 'RandomApply':
            for nested in transform.transforms:
                if nested.type == 'ColorJitter':
                    augmentation['color_jitter'] = {
                        'enabled': True,
                        'prob': transform.prob,
                        'brightness': nested.brightness,
                        'contrast': nested.contrast,
                        'saturation': nested.saturation,
                        'hue': nested.hue
                    }

        elif transform_type == 'RandomErasing':
            augmentation['random_erasing'] = {
                'enabled': True,
                'erase_prob': transform.erase_prob,
                'min_area_ratio': transform.min_area_ratio,
                'max_area_ratio': transform.max_area_ratio
            }

        elif transform_type == 'RandAugment':
            augmentation['rand_augment'] = {
                'enabled': True,
                'policies': transform.policies,
                'num_policies': transform.num_policies,
                'magnitude_level': transform.magnitude_level
            }

    return augmentation


# --------------------------------------------------
# Result storage
# --------------------------------------------------

def save_result(
    experiment_id,
    experiment_dir,
    args,
    cfg,
    return_code,
    duration,
    metrics
):
    """Save experiment metadata and metrics."""

    optimizer_cfg = dict(cfg.optim_wrapper.optimizer)
    loss_cfg = dict(cfg.model.head.loss)

    result = {
        'experiment_id': experiment_id,
        'created_at': datetime.now().astimezone().isoformat(),
        'status': 'completed' if return_code == 0 else 'failed',
        'return_code': return_code,
        'duration_seconds': round(duration, 2),

        'hyperparameters': {
            'max_epochs': cfg.train_cfg.max_epochs,
            'optimizer': optimizer_cfg,
            'loss': loss_cfg,
            'batch_size': cfg.train_dataloader.batch_size,
            'seed': args.seed,
            'scheduler': cfg.param_scheduler,
            'augmentation': get_augmentation_config(cfg)
        },

        'metrics': metrics,

        'files': {
            'config': 'config.py',
            'log': 'train.log',
            'work_dir': 'work_dir'
        }
    }

    result_path = experiment_dir / 'result.json'

    result_path.write_text(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
            default=str
        ),
        encoding='utf-8'
    )

    return result


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description='MMPretrain experiment runner'
    )

    # Optimizer
    parser.add_argument('--optimizer-type', type=str,
                        choices=['SGD', 'Adam', 'AdamW'],
                        default=None)
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=None)
    parser.add_argument('--momentum', type=float, default=None)
    
    # Scheduler
    parser.add_argument(
        '--scheduler-type',
        type=str,
        choices=[
            'MultiStepLR',
            'StepLR',
            'CosineAnnealingLR',
            'ExponentialLR'
        ],
        default=None
    )

    parser.add_argument('--scheduler-gamma', type=float, default=None)
    parser.add_argument('--scheduler-milestones', type=int, nargs='+', default=None)
    parser.add_argument('--scheduler-step-size', type=int, default=None)
    parser.add_argument('--scheduler-t-max', type=int, default=None)
    parser.add_argument('--scheduler-eta-min', type=float, default=None)

    # Training
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)

    # Loss
    parser.add_argument('--loss-type', type=str,
                        choices=[
                            'CrossEntropyLoss',
                            'LabelSmoothLoss',
                            'FocalLoss',
                            'AsymmetricLoss'
                        ],
                        default=None)

    parser.add_argument('--loss-weight', type=float, default=None)

    # Label Smooth Loss
    parser.add_argument('--label-smooth-val', type=float, default=None)

    # Focal Loss
    parser.add_argument('--focal-gamma', type=float, default=None)
    parser.add_argument('--focal-alpha', type=float, default=None)

    # Asymmetric Loss
    parser.add_argument('--asymmetric-gamma-pos', type=float, default=None)
    parser.add_argument('--asymmetric-gamma-neg', type=float, default=None)
    parser.add_argument('--asymmetric-clip', type=float, default=None)

    # Data Augmentation
    def parse_bool(value):
        normalized = value.lower()

        if normalized == 'true':
            return True
        if normalized == 'false':
            return False

        raise argparse.ArgumentTypeError(
            "Boolean value must be 'true' or 'false'."
        )

    parser.add_argument(
        '--augmentation-random-resized-crop',
        type=parse_bool,
        default=False
    )
    parser.add_argument(
        '--augmentation-random-flip',
        type=parse_bool,
        default=False
    )
    parser.add_argument(
        '--augmentation-color-jitter',
        type=parse_bool,
        default=False
    )
    parser.add_argument(
        '--augmentation-random-erasing',
        type=parse_bool,
        default=False
    )
    parser.add_argument(
        '--augmentation-rand-augment',
        type=parse_bool,
        default=False
    )

    parser.add_argument('--crop-ratio-min', type=float, default=None)
    parser.add_argument('--flip-prob', type=float, default=None)
    parser.add_argument('--color-jitter-prob', type=float, default=None)
    parser.add_argument('--color-jitter-strength', type=float, default=None)
    parser.add_argument('--erase-prob', type=float, default=None)
    parser.add_argument('--erase-ratio', type=float, default=None)
    parser.add_argument('--rand-augment-num-ops', type=int, default=None)
    parser.add_argument('--rand-augment-magnitude', type=int, default=None)

    args = parser.parse_args()

    # Validate arguments
    validate_args(args)

    # Validate paths
    if not BASE_CONFIG.exists():
        raise FileNotFoundError(
            f'Base config not found: {BASE_CONFIG}'
        )

    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(
            f'Train script not found: {TRAIN_SCRIPT}'
        )

    # Create experiment
    experiment_id, experiment_dir = create_experiment_dir()

    print('=' * 60)
    print(f'Experiment ID: {experiment_id}')
    print(f'Experiment directory: {experiment_dir}')
    print('=' * 60)

    # Generate config
    cfg, config_path = generate_config(args, experiment_dir)

    print('\nHyperparameters:')

    hyperparameters = {
        'max_epochs': cfg.train_cfg.max_epochs,
        'optimizer': dict(cfg.optim_wrapper.optimizer),
        'loss': dict(cfg.model.head.loss),
        'batch_size': cfg.train_dataloader.batch_size,
        'seed': args.seed,
        'scheduler': cfg.param_scheduler,
        'augmentation': get_augmentation_config(cfg)
    }

    print(json.dumps(
        hyperparameters,
        indent=4,
        ensure_ascii=False,
        default=str
    ))

    # Execute training
    log_path = experiment_dir / 'train.log'

    return_code, duration = run_training(
        config_path,
        log_path
    )

    # Collect metrics
    metrics = collect_metrics(log_path)

    # Save result
    result = save_result(
        experiment_id,
        experiment_dir,
        args,
        cfg,
        return_code,
        duration,
        metrics
    )

    print('\n' + '=' * 60)
    print('Experiment Result')
    print('=' * 60)

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False,
        default=str
    ))

    if return_code != 0:
        sys.exit(return_code)


if __name__ == '__main__':
    main()
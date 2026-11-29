
# ============================================================
# PASCAL VOC 2007 Multi-label Classification
# Model: ResNet-18
# Framework: MMPretrain 1.2.0
# ============================================================

# ============================================================
# Dataset
# ============================================================

dataset_type = 'VOC'

data_root = '/workspace/dataset/VOCdevkit/VOC2007'

classes = [
    'aeroplane',
    'bicycle',
    'bird',
    'boat',
    'bottle',
    'bus',
    'car',
    'cat',
    'chair',
    'cow',
    'diningtable',
    'dog',
    'horse',
    'motorbike',
    'person',
    'pottedplant',
    'sheep',
    'sofa',
    'train',
    'tvmonitor',
]

# ============================================================
# Data Pipeline
# ============================================================

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(224, 224)),
    dict(
        type='PackInputs',
        meta_keys=(
            'sample_idx',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
            'flip',
            'flip_direction',
            'gt_label_difficult'
        )
    ),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(224, 224)),
    dict(
        type='PackInputs',
        meta_keys=(
            'sample_idx',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
            'flip',
            'flip_direction',
            'gt_label_difficult'
        )
    ),
]

# ============================================================
# DataLoader
# ============================================================

train_dataloader = dict(
    batch_size=32,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='DefaultSampler',
        shuffle=True,
    ),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        split='trainval',
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=32,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='DefaultSampler',
        shuffle=False,
    ),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        split='test',
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=32,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='DefaultSampler',
        shuffle=False,
    ),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        split='test',
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

# ============================================================
# Model
# ============================================================

model = dict(
    type='VOCImageClassifier',

    data_preprocessor=dict(
        num_classes=20,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        std=[
            58.395,
            57.12,
            57.375,
        ],
        to_rgb=True,
    ),

    backbone=dict(
        type='ResNet',
        depth=18,
        num_stages=4,
        out_indices=(3,),
        style='pytorch',
        init_cfg=dict(
            type='Pretrained',
            checkpoint=(
                'https://download.openmmlab.com/mmclassification/v0/resnet/resnet18_8xb32_in1k_20210831-fbbb1da6.pth'
            ),
            prefix='backbone',
        ),
    ),

    neck=dict(
        type='GlobalAveragePooling',
    ),

    head=dict(
        type='MultiLabelLinearClsHead',
        num_classes=20,
        in_channels=512,
        loss=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            loss_weight=1.0,
        ),
        thr=0.5,
    ),
)

# ============================================================
# Evaluation
# ============================================================

val_evaluator = [
    dict(type='VOCAveragePrecision'),
    dict(type='VOCMultiLabelMetric'),
    dict(type='VOCLossMetric'),
]

test_evaluator = [
    dict(type='VOCAveragePrecision'),
    dict(type='VOCMultiLabelMetric'),
]

# ============================================================
# Optimizer
# ============================================================

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='SGD',
        lr=0.01,
        momentum=0.9,
        weight_decay=0.0001,
    ),
)

# ============================================================
# Learning Rate Scheduler
# ============================================================

param_scheduler = [
    dict(
        type='MultiStepLR',
        by_epoch=True,
        milestones=[30, 60],
        gamma=0.1,
    ),
]

# ============================================================
# Training Configuration
# ============================================================

train_cfg = dict(
    by_epoch=True,
    # max_epochs=80,
    max_epochs=5,
    val_interval=1,
)

val_cfg = dict()

test_cfg = dict()

# ============================================================
# Hooks
# ============================================================

default_hooks = dict(
    timer=dict(
        type='IterTimerHook',
    ),
    logger=dict(
        type='LoggerHook',
        interval=50,
    ),
    param_scheduler=dict(
        type='ParamSchedulerHook',
    ),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=3,
        save_best='auto',
    ),
    sampler_seed=dict(
        type='DistSamplerSeedHook',
    ),
)

# ============================================================
# Logging
# ============================================================

log_level = 'INFO'

log_processor = dict(
    type='LogProcessor',
    window_size=50,
    by_epoch=True,
)

# ============================================================
# Environment
# ============================================================

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(
        mp_start_method='fork',
        opencv_num_threads=0,
    ),
    dist_cfg=dict(
        backend='nccl',
    ),
)

# ============================================================
# Runtime
# ============================================================

default_scope = 'mmpretrain'

work_dir = '/workspace/work_dirs/resnet18_voc2007_multilabel'

load_from = None

resume = False

# ============================================================
# Randomness
# ============================================================

randomness = dict(
    seed=0,
    deterministic=False,
)

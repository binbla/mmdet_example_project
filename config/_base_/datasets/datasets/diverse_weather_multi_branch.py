'''
===========================================================================
Project: mmdetection
Author: @binbla
Date: 2023-11-15 15:28:00
Last Modified by: @binbla
Last Modified at: 2024-06-12 10:00:00
Description: diverse weather dataset config file. It defines the dataset, 
    data pipeline, dataloader, and evaluator for training and testing on 
    the Diverse Weather Dataset.
Features: Custom dataset, data augmentation, multi-dataset evaluation.
===========================================================================
'''
# ========================================================================

# 基础变量
dataset_type = 'DiverseWeatherDataset'
data_root = '/data2/datasets/diverse_weather/'
classwise = True  # 是否评估各类别的mAP
format_only = False  # 是否只进行格式化输出(只有在某些特殊场景下需要，比如提交kaggle等竞赛时)
backend_args = None
use_mp_eval = True  # 是否使用多进程评估

# ========================================================================

# 多分支数据增强管道
weak_pipeline = [
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'flip',
                    'flip_direction')),
]
strong_pipeline = [  # 亮度、对比度、饱和度变换
    dict(type='RandomApply',
         transforms=[dict(type='SCGTransform', v1_scale=0.005, v2_scale=0.7, seed=42)],
         prob=0.5),
    dict(type='RandomApply',
         transforms=[
             dict(type='Contrast', min_mag=0.6, max_mag=1.4),
             dict(type='Brightness', min_mag=0.6, max_mag=1.4),
             dict(type='Saturation', min_mag=0.6, max_mag=1.4),
         ],
         prob=0.8),
    dict(type='RandomApply', transforms=[dict(type='KeepGTOnly')], prob=0.3),

    # 低概率失色
    dict(type='RandomApply', transforms=[dict(type='Saturation', min_mag=0, max_mag=0)], prob=0.2),
    # 再加一些模糊
    dict(type='RandomApply', transforms=[dict(type='Blur', sigma=(0.1, 2.0))], prob=0.5),
    # 随机擦除
    dict(type='RandomApply',
         transforms=[
             dict(type='RandomEraseTransform', sl=0.05, sh=0.15, r1=0.3, r2=3.3, value='random'),
         ],
         prob=0.7),
    dict(type='RandomApply',
         transforms=[
             dict(type='RandomEraseTransform', sl=0.02, sh=0.15, r1=0.1, r2=6, value='random'),
         ],
         prob=0.5),
    dict(type='RandomApply',
         transforms=[
             dict(type='RandomEraseTransform', sl=0.02, sh=0.15, r1=0.05, r2=8, value='random'),
         ],
         prob=0.3),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'flip',
                    'flip_direction')),
]
branch_fields = ['teacher', 'student']
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', direction='horizontal', prob=0.5),
    dict(type='Resize', scale=(1280, 720), keep_ratio=True),
    dict(
        type='MultiBranch',
        branch_field=branch_fields,
        teacher=weak_pipeline,
        student=strong_pipeline,
    )
]

# ========================================================================

# 验证和测试数据增强管道
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1280, 720), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

# ========================================================================
# 分别定义各个数据集
# DC
daytime_clear = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/daytime_clear_annotations_f.json',
    data_prefix=dict(img='daytime_clear_train/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    pipeline=train_pipeline,
    backend_args=backend_args,
)
daytime_clear_test = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/daytime_clear_annotations_f.json',
    data_prefix=dict(img='daytime_clear_train/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    pipeline=test_pipeline,
    backend_args=backend_args,
)
daytime_clear_metric = dict(type='CocoMetric',
                            ann_file=data_root + 'annotations/daytime_clear_annotations_f.json',
                            metric=['bbox'],
                            format_only=format_only,
                            classwise=classwise,
                            use_mp_eval=use_mp_eval,
                            prefix='daytime_clear',
                            backend_args=backend_args)
# DF
daytime_foggy = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/daytime_foggy_annotations_f.json',
    data_prefix=dict(img='daytime_foggy_test/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    test_mode=True,
    pipeline=test_pipeline,
    backend_args=backend_args,
)
daytime_foggy_metric = dict(type='CocoMetric',
                            ann_file=data_root + 'annotations/daytime_foggy_annotations_f.json',
                            metric=['bbox'],
                            format_only=format_only,
                            classwise=classwise,
                            use_mp_eval=use_mp_eval,
                            prefix='daytime_foggy',
                            backend_args=backend_args)
# DR
dusk_rainy = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/dusk_rainy_annotations_f.json',
    data_prefix=dict(img='dusk_rainy_test/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    test_mode=True,
    pipeline=test_pipeline,
    backend_args=backend_args,
)
dusk_rainy_metric = dict(type='CocoMetric',
                         ann_file=data_root + 'annotations/dusk_rainy_annotations_f.json',
                         metric=['bbox'],
                         format_only=format_only,
                         classwise=classwise,
                         use_mp_eval=use_mp_eval,
                         prefix='dusk_rainy',
                         backend_args=backend_args)
# NR
night_rainy = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/night_rainy_annotations_f.json',
    data_prefix=dict(img='night_rainy_test/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    test_mode=True,
    pipeline=test_pipeline,
    backend_args=backend_args,
)
night_rainy_metric = dict(type='CocoMetric',
                          ann_file=data_root + 'annotations/night_rainy_annotations_f.json',
                          metric=['bbox'],
                          format_only=format_only,
                          classwise=classwise,
                          use_mp_eval=use_mp_eval,
                          prefix='night_rainy',
                          backend_args=backend_args)
# NS
night_sunny = dict(
    type=dataset_type,
    data_root=data_root,
    ann_file='annotations/night_sunny_annotations_f.json',
    data_prefix=dict(img='night_sunny_test/'),
    filter_cfg=dict(filter_empty_gt=True, min_size=32),
    test_mode=True,
    pipeline=test_pipeline,
    backend_args=backend_args,
)
night_sunny_metric = dict(type='CocoMetric',
                          ann_file=data_root + 'annotations/night_sunny_annotations_f.json',
                          metric=['bbox'],
                          format_only=format_only,
                          classwise=classwise,
                          use_mp_eval=use_mp_eval,
                          prefix='night_sunny',
                          backend_args=backend_args)

# ========================================================================

# 打包数据集定义成ConcatDataset

# 验证数据集
val_datasets = dict(type='ConcatDataset',
                    datasets=[daytime_foggy, dusk_rainy, night_rainy, night_sunny])

val_datasets_prefixes = ['dw', 'dw', 'dw', 'dw']
val_datasets_metrics = [
    daytime_foggy_metric, dusk_rainy_metric, night_rainy_metric, night_sunny_metric
]
# 测试数据集
test_datasets = dict(
    type='ConcatDataset',
    datasets=[daytime_clear_test, daytime_foggy, dusk_rainy, night_rainy, night_sunny])
test_datasets_prefixes = ['dw', 'dw', 'dw', 'dw', 'dw']
test_datasets_metrics = [
    daytime_clear_metric, daytime_foggy_metric, dusk_rainy_metric, night_rainy_metric,
    night_sunny_metric
]

# ========================================================================

# 定义训练数据加载器，iter就用InfiniteSampler，epoch就用DefaultSampler(epoch方式千万不要用InfiniteSampler!)
train_dataloader = dict(batch_size=16,
                        num_workers=16,
                        persistent_workers=True,
                        sampler=dict(type='InfiniteSampler', shuffle=True),
                        batch_sampler=dict(type='AspectRatioBatchSampler'),
                        dataset=daytime_clear)

val_dataloader = dict(batch_size=16,
                      num_workers=16,
                      persistent_workers=True,
                      drop_last=False,
                      sampler=dict(type='DefaultSampler', shuffle=False),
                      dataset=val_datasets)
val_evaluator = dict(type='MultiDatasetsEvaluator',
                     metrics=val_datasets_metrics,
                     dataset_prefixes=val_datasets_prefixes)

test_dataloader = dict(batch_size=16,
                       num_workers=16,
                       persistent_workers=True,
                       drop_last=False,
                       sampler=dict(type='DefaultSampler', shuffle=False),
                       dataset=test_datasets)
# MultiDatasetsEvaluator 可以参考 mmdet/evaluation/evaluator/multi_datasets_evaluator.py
test_evaluator = dict(type='MultiDatasetsEvaluator',
                      metrics=test_datasets_metrics,
                      dataset_prefixes=test_datasets_prefixes)

# ========================================================================

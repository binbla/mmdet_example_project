# training schedule for 20k iterations
train_cfg = dict(type='IterBasedTrainLoop', max_iters=15000, val_interval=1500)  # 每1500次迭代验证一次
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# learning rate scheduler
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
         end=500),  # 500 iterations for linear warm-up
    dict(type='MultiStepLR',
         begin=0,
         end=15000,
         by_epoch=False,
         milestones=[12000, 13500],
         gamma=0.1)  # milestones in iterations
]

# optimizer
optim_wrapper = dict(type='OptimWrapper',
                     optimizer=dict(type='AdamW', lr=0.00006, betas=(0.9, 0.999),
                                    weight_decay=0.01))

# Default setting for scaling LR automatically
#   - `enable` means enable scaling LR automatically
#       or not by default.
#   - `base_batch_size` = (8 GPUs) x (2 samples per GPU).
auto_scale_lr = dict(enable=False, base_batch_size=16)

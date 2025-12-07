# training schedule for 20k iterations
train_cfg = dict(type='IterBasedTrainLoop', max_iters=10000, val_interval=1000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# learning rate scheduler
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
         end=100),  # 100 iterations for linear warm-up
    # stable lr: 100 → 15000 step
    dict(type='ConstantLR', factor=1.0, begin=100, end=7000, by_epoch=False),
    dict(type='CosineAnnealingLR', begin=7000, end=10000, T_max=3000, eta_min=1e-6, by_epoch=False),
]

# optimizer
# 使用了amp半精度优化器
# 同时还使用了梯度累积，相当于把batch size从16变成了32（单卡）：这个调参可能需要谨慎，容易炸
# batch_size在dataset里面的dataloader控制
optim_wrapper = dict(type='AmpOptimWrapper',
                     loss_scale='dynamic',
                     optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001),
                     accumulative_counts=2)

# Default setting for scaling LR automatically
#   - `enable` means enable scaling LR automatically
#       or not by default.
#   - `base_batch_size` = (8 GPUs) x (2 samples per GPU).
auto_scale_lr = dict(enable=False, base_batch_size=16)

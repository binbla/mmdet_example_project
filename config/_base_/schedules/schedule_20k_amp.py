# training schedule for 20k iterations
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=1000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# learning rate scheduler
# 提供更细粒度的学习率下降控制，一般是在15k左右泛化能力最好，然后泛化能力会快速下降
# 所以，100个step线性预热，接着在15000步之前保持不变，之后开始余弦退火下降到1e-6
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0,
         end=100),  # 100 iterations for linear warm-up
    # stable lr: 100 → 15000 step
    dict(type='ConstantLR', factor=1.0, begin=100, end=15000, by_epoch=False),
    dict(type='CosineAnnealingLR', begin=15000, end=20000, T_max=5000, eta_min=1e-6,
         by_epoch=False),
    #     dict(type='MultiStepLR',
    #          begin=0,
    #          end=20000,
    #          by_epoch=False,
    #          milestones=[15000, 16000, 17000, 18000, 19000],
    #          gamma=0.5)
]

# optimizer
# 使用了amp半精度优化器
# 同时还使用了梯度累积，相当于把batch size从16变成了32（单卡）：这个调参可能需要谨慎，容易炸
# batch_size在dataset里面的dataloader控制
optim_wrapper = dict(type='AmpOptimWrapper',
                     loss_scale='dynamic',
                     optimizer=dict(type='SGD', lr=0.06, momentum=0.9, weight_decay=0.0001),
                     accumulative_counts=2)

# Default setting for scaling LR automatically
#   - `enable` means enable scaling LR automatically
#       or not by default.
#   - `base_batch_size` = (8 GPUs) x (2 samples per GPU).
auto_scale_lr = dict(enable=False, base_batch_size=16)

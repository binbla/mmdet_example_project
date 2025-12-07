# model

在这里实现自己的模型，按照最普通的实现方案，理应包括：detector, backbone, head, block

模型的整体架构由 detector 实现，控制数据流量传播

backbone 是模型的核心组件，用以提取图像特征。

block 是模块中会使用到的封装模块，将 block 分离出来会比较好，让组件的代码保持 clean

head 是输出头，在这里实现单阶段，二阶段或更多阶段的检测输出。

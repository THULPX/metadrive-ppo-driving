# 实现与数据来源

- [MetaDrive 官方训练 Notebook](https://github.com/metadriverse/metadrive/blob/20057ec69f622f0f2657141ec6d460a729b703d9/documentation/source/training.ipynb)。复现分支采用其 PPO 网络、单弯道、动作离散化和滚动缓冲区设置。
- [MetaDrive 源码及许可证](https://github.com/metadriverse/metadrive/tree/20057ec69f622f0f2657141ec6d460a729b703d9)。固定到提交 `20057ec69f622f0f2657141ec6d460a729b703d9`，使用 Apache-2.0 许可。程序化道路和交通由本机生成，仿真资源由 MetaDrive 对应版本的发布页下载。
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 提供 PPO 优化器及进程化采样，版本 2.7.1。

训练和评估使用程序化仿真。图和 CSV 由本项目脚本从本机运行记录生成。上游源码、资源缓存和本机模型权重按各自许可证与运行环境处理。

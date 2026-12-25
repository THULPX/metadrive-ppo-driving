# MetaDrive 自动驾驶强化学习｜分层 PPO 调速

在 MetaDrive 复现官方 PPO 自动驾驶基线。从直接学习转向与油门，进一步实现由 PPO 选择目标速度、由反馈控制器执行转向与纵向控制的分层方案。

[完整演示文稿及逐页讲稿](ppt/metadrive-ppo-driving.pptx) · [上游与许可](sources.md) · [新版逐回合数据](benchmarks/v2/runs.csv) · [汇总](benchmarks/v2/summary.csv) · [配对差值](benchmarks/v2/mean-delta.csv)

## 关键实测结果

在方案固定后首次运行的 12 张单弯道地图上，每个训练策略以 3 个种子在两档交通密度下测试，共 72 次。**分层调速 PPO 全部到达，碰撞、驶出道路均为 0。** 相同底层控制下，固定 32 km/h 也全部到达，PPO 将平均到达时间缩短 **3.44 秒（14.75%）**。

| 策略 | 到达 | 碰撞 | 驶出道路 | 到达回合平均用时 |
| --- | ---: | ---: | ---: | ---: |
| 热启动直接控制 PPO | 6 / 72 | 17 | 49 | 13.32 秒 |
| 固定 32 km/h | 24 / 24 | 0 | 0 | 23.34 秒 |
| 固定 44 km/h | 24 / 24 | 0 | 0 | 19.11 秒 |
| **分层调速 PPO** | **72 / 72** | **0** | **0** | **19.90 秒** |

固定速度控制器每个条件只运行一次。用时统计限于到达回合，热启动组的时间仅代表 6 次成功。固定 44 km/h 在这批地图上快于 PPO，在原测试中的急弯出现 2 次驶出道路。分层调速 PPO 在全部四组地图合计到达 288/288 次，其中最后 72 次为方案固定后的验证。

![独立验证中各方法的到达、碰撞及驶出道路次数](docs/images/highlights/results.png)

## 技术架构与场景

6 维观测包含车速、前方曲率、横向偏移、航向误差、前车间距与接近速度。PPO Actor 从 24、32、44 km/h 中选择目标速度，横向双 PID 负责车道跟踪，纵向跟驰控制根据间距和相对速度约束油门。训练奖励在默认环境奖励上加入速度偏好及基于曲率的横向加速度超限代价。仿真以 0.1 秒周期执行合成动作。

![分层 PPO 调速、双 PID 转向及跟驰控制架构](docs/images/highlights/architecture.png)

![三组配对场景中的热启动、固定高速和分层 PPO 轨迹](docs/images/highlights/scenes.png)

![急弯前的目标速度档位与实测车速曲线](docs/images/v2/speed-traces.png)

图中的叉号表示回合终点。控制器直接使用仿真车道几何和车辆状态，结果覆盖单弯道路和两档模拟交通密度。

## 基线与迭代记录

- 官方基线按照采样批次运行 311,296 步，在无交通训练场景第 129 步到达。[单弯道回放](docs/images/reference.png) · [记录](benchmarks/reference.csv)
- 连续双弯道实验中，两种奖励的到达率均为 0/48，车道居中奖励使碰撞从 18 次增到 21 次。[结果](benchmarks/overall.csv) · [学习曲线](docs/images/training-success.png)
- 在离散策略的等目标域预算对照中，预训练热启动将到达次数从 0/72 提升至 7/72，碰撞从 6 次增到 14 次。[分种子记录](benchmarks/transfer/by-seed.csv) · [成功与碰撞回放](docs/images/transfer/replay.png)

## 复现

实测设备为装有 RTX 3050 Laptop 4 GB 的 Windows 笔记本。模型和无渲染仿真运行在 Core i7-11800H CPU 上。安装使用 Git 与 Python 3.12。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py -m metadrive.pull_asset
& $py run.py --method reference --workers 4 --output results/main
foreach ($seed in 0,1,2) {
    & $py run.py --method transfer --workers 2 --seed $seed --reference-checkpoint results/main/reference-0/policy.zip --output results/transfer
    foreach ($method in 'residual','adaptive','pace','cruise','warm_start') {
        & $py residual.py --method $method --seed $seed
    }
    foreach ($method in 'cruise','warm_start') {
        & $py residual.py --method $method --seed $seed --blind-only
    }
}
foreach ($method in 'fixed32','fixed44') {
    & $py residual.py --method $method
    & $py residual.py --method $method --blind-only
}
& $py analyze_v2.py
& $py -m unittest discover -s tests -v
```

连续 PPO 对照可对种子 0、1 分别运行 `run.py --method both --workers 4 --seed <seed> --output results/main`，再运行 `analyze.py --runs results/main`。新版统计命令会根据新日志更新对应 CSV 与场景图，模型和原始轨迹写入 `results/`。

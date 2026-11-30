# Panthera 单臂 OpenPI 在线评估

使用外部 OpenPI 训练环境加载 `pi05_panthera_lora` 的 PyTorch checkpoint，
通过本地 WebSocket 驱动 RoboTwin 的 `move_pillbottle_pad` 仿真。
仿真环境与模型环境分开运行，不需要在 RoboTwin 中安装完整 OpenPI。

## 批量运行

在任意目录执行：

```bash
python3 /data/panghaoyun/project/Panthera-HT_RoboTwin/RoboTwin/policy/openpi_panthera/evaluate_checkpoints.py \
  --checkpoint-root /data/panghaoyun/project/openpi/checkpoints/pi05_panthera_lora/pillbottle_lora_6gpu_bs24_20261028_210555 \
  --steps all \
  --episodes 3 \
  --gpu 0
```

`--steps all` 在启动时读取已经保存完毕的数字目录，不追踪训练中新出现的 checkpoint，
也不读取 `tmp_*`。单独评估可用 `--steps 4000`，比较多个版本可用 `--steps 4000 5000`。
需要更多样本时增加 `--episodes`；3 回合仅用于确认端到端流程，不能作为可靠的性能排名。

比较两个 checkpoint 的 30 场景基准：

```bash
python3 /data/panghaoyun/project/Panthera-HT_RoboTwin/RoboTwin/policy/openpi_panthera/evaluate_checkpoints.py \
  --checkpoint-root /data/panghaoyun/project/openpi/checkpoints/pi05_panthera_lora/pillbottle_lora_6gpu_bs24_20261028_210555 \
  --steps 2000 15000 --episodes 30 --paired-scenes --gpu 0 --eval-timeout 7200 \
  --output /data/panghaoyun/project/Panthera-HT_RoboTwin/work/openpi_rollout/my_benchmark30
```

`--paired-scenes` 会把首个 checkpoint 的专家可解场景保存为 `scenes.json`，包括被专家筛除的种子及原因。
后续 checkpoint 复用该清单，不再重新筛选；瓶子和目标位姿、背景、桌高与指令不一致会立即报错。
该基准扩充同一任务的随机场景，不代表增加新任务或分布外评测。指令生成数量与 `--episodes` 相关，
因此 30 回合运行的指令可能与之前 3 回合运行不同；比较以同一批中的两个模型为准。

运行完成后审计视频、动作和配对结果，并生成 Wilson 区间、配对 bootstrap 差值区间及精确 McNemar 检验：

```bash
/data/panghaoyun/miniconda/envs/RoboTwin/bin/python \
  /data/panghaoyun/project/Panthera-HT_RoboTwin/RoboTwin/policy/openpi_panthera/compare_benchmark.py \
  /data/panghaoyun/project/Panthera-HT_RoboTwin/work/openpi_rollout/my_benchmark30
```

输出 `REPORT.md`、`comparison.json` 和 `paired_episodes.csv`。物理失败项可以重叠，不能将各项失败数相加作为失败回合数。

默认使用：

- OpenPI：`/data/panghaoyun/project/openpi/.venv/bin/python`，可通过 `--openpi-root` 更改。
- 仿真：`/data/panghaoyun/miniconda/envs/RoboTwin`，可通过 `--sim-env` 更改。
- 本地端口：8765，可通过 `--port` 更改；占用时直接报错。
- GPU：`--gpu` 控制 PyTorch 与 cuRobo 的 CUDA 设备；SAPIEN Vulkan 渲染器仍使用其自动选择的设备。
- 输出：项目的 `work/openpi_rollout/<时间戳>/`；也可用 `--output` 指定一个尚不存在的目录。

脚本逐个启动模型服务、检查 `/healthz`、验证模型服务返回的 checkpoint 路径，
完成该版本的仿真后释放进程和显存，再加载下一个版本。
遇到模型加载失败、推理错误、仿真错误或超时会以非零状态退出，保留日志和已完成回合。
启动超时默认 300 秒，每个 checkpoint 的评估超时默认 3600 秒，可用
`--startup-timeout` 和 `--eval-timeout` 调整。

## 评估协议

- 双路 RGB：头部相机 `240×320`、腕部相机 `360×640`；由训练时的 transform 缩放。
- 状态和动作：6 个关节角度 + 1 个归一化夹爪值，顺序与训练数据一致。
- 服务器加载 checkpoint 自带的归一化统计量，恢复绝对关节目标。
- 每次预测 50 步，默认执行 10 步后重新观测，支持 `--action-steps 1..50`。
- 单臂动作仅驱动左侧执行通道，避免右侧别名重复控制同一个机械臂；沿用 TOPP 插值和 250 Hz 物理步进。
  TOPP 对微小关节变化发生数值求解失败时，使用保持相同起终点、满足原速度和加速度限制的五次插值；
  次数记录在 `action_interpolation_fallbacks`，不会跳过动作或修改成功判定。
- 遵循 RoboTwin 的专家可解场景筛选，`--seed 0` 从环境种子 100000 开始，每回合上限 400 个动作。
- 使用 unseen 指令。语言生成按场景种子固定，模型噪声按场景与请求序号固定，
  `--inference-seed` 可改变采样。GPU 物理运算仍可能存在数值差异。
- `move_pillbottle_pad_panthera_single_dr_eval.yml` 的随机背景、光照、桌高和相机扰动与训练 manifest 一致。
  RTX 5090 上关闭不兼容的 OIDN 去噪，保留 32 spp、8 层光追深度；这与训练图像的去噪设置有差异。

## 输出和指标

总目录中的 `summary.json` 汇总每个 checkpoint，`status: complete` 表示所有请求回合正常结束。
每个 checkpoint 子目录包含：

- `results.json`：逐回合种子、指令、动作数、耗时、推理次数、任务及物理结果。
- `episodeN.mp4`：头部相机录像，10 fps；这是动作采样录像，并非真实时间回放。
- `episodeN_actions.jsonl`：每次请求的状态、执行的动作块、推理延迟。
- `physics_validation/episodeN_physics.json`：抓取、抬升、跟随、碰撞、释放等检查及轨迹。
- `config.json`、`launch.json`、`server.log`、`eval.log`：配置、精确启动参数和诊断日志。
- `_result.txt`：RoboTwin 原生结果摘要。回合异常时另写 `error.json`。

`success_rate` 使用任务原有的成功判定；`physical_success_rate` 使用仓库现有的物理质量规则。
任务成功不代表物理检查通过。碰撞、穿透或释放不合格应查看对应 physics JSON，
不应通过放宽阈值来提高评估分数。物理规则中的阈值目前标记为 `provisional`。

2026-10-29 的批量验证输出位于 `work/openpi_rollout/20261029_ckpts/`
和 `work/openpi_rollout/20261029_ckpts_continued/`。
第一批中的 3999 步中断记录保留用于诊断；该版本的完整结果使用 continued 目录。
统一核验后的汇总为 `work/openpi_rollout/20261029_report/summary.json` 和 `REPORT.md`，
示例视频为同目录的 `example_2000_episode2.mp4`。18 个视频均已逐帧解码，
动作、场景种子、指令及物理报告已交叉核验。

TOPP 数值失败的回归检查可独立运行：

```bash
/data/panghaoyun/miniconda/envs/RoboTwin/bin/python \
  /data/panghaoyun/project/Panthera-HT_RoboTwin/RoboTwin/envs/robot/trajectory_test.py
```

## RTC 动作前缀

RTC 模型评估可以传入 `--rtc-prefix-len 3`（默认 0，关闭）。例如：

```bash
python3 /data/panghaoyun/project/Panthera-HT_RoboTwin/RoboTwin/policy/openpi_panthera/evaluate_checkpoints.py \
  --checkpoint-root /data/panghaoyun/project/openpi/checkpoints/pi05_panthera_sim_real_rtc/pillbottle_sim_real_rtc_base_4gpu_bs8_20261029 \
  --steps 80000 --train-config pi05_panthera_sim_real_rtc \
  --episodes 3 --action-steps 10 --rtc-prefix-len 3 --gpu 0
```

第一轮没有前缀。之后将上一次预测中实际已执行动作之后的 3 步作为前缀；
例如执行索引 0..9 后，下一轮锁定旧预测的 10..12，并从这 3 步开始执行新块。
每个 episode 重置缓存。日志记录实际传入的前缀和长度，客户端检查服务器返回的绝对前缀一致。

WebSocket 请求字段为 `rtc_prefix_len` 和 `rtc_prev_actions`（未批处理的
`[prefix_len, 7]` 绝对关节/夹爪目标）。Policy 使用当前观测重新做 delta、checkpoint
归一化和维度补齐，再传入模型的 `prev_actions`/`prefix_len`；不能直接重用上一轮归一化动作。

前缀必须小于训练的 `max_delay`（当前为 7，允许 1..6），且不能超过执行块长度或剩余预测长度。
旧版非 RTC 模型拒绝非零前缀。默认 0 保留原来的推理行为。
此模式是同步前缀锁定，不包含并发执行、真实延迟测量或延迟模拟。

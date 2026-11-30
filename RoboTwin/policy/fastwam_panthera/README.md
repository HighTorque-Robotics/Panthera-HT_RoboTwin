# Panthera FastWAM 20000 固定场景评测

权重位于项目根目录的 `checkpoints/fastwam_panthera_step_020000/`；Wan VAE、UMT5 编码器及 tokenizer 位于 `checkpoints/Wan2.2-TI2V-5B/`。原 FastWAM checkpoint 的 LoRA 已合并。

模型由 FluxVLA 的 `FastWAMVLA` / `FastWAMHead` 执行。OpenPI 仅提供 WebSocket 通信协议，不参与模型计算。MoT、状态编码器、VAE、文本编码器均以 `strict=True` 加载。服务没有依赖原上游 FastWAM 安装，也不修改共享 conda 环境。

## 历史评测标准

- 固定清单：`work/openpi_rollout/20261030_benchmark30_15000_25000_35000/scenes.json`，SHA-256 为 `98f0286c0963263ada147200ba9b9b1f21d9c82f9b9f59a48503b0ad1fa21900`。
- 任务配置：`move_pillbottle_pad_panthera_single_dr_eval`，unseen 指令、30 个历史专家可解场景。
- 每场最多 400 个动作，每次执行 10 个动作后重新观测；seed=0、inference_seed=0，RTC 关闭。
- 相机、光照、背景、桌高随机化、250 Hz 物理步进、TOPP 和原有插值回退、任务停止条件、物理判据均复用原评测。
- 策略随机种子为 `inference_seed + eval_seed * 1000 + call_index`，每场重置调用编号。

本机 `envs/move_pillbottle_pad.py` 在历史评测后改过物体采样范围。`eval_historical.py` 仅在本次进程内注册 `historical_task.py` 中的历史实现，再运行既有 `script/eval_policy.py`。历史任务快照来自提交 `2aee31ad75cb7b0cd779540441c6025853a5b60d`，SHA-256 及工作区原文件摘要见 `historical_task_manifest.json`。工作区现有任务文件保留。场景清单复用时仍由原 `SceneManifest` 校验物体位姿、背景和指令，有不一致立即终止。

## FastWAM 模型约定

保留训练包自身的 32 步预测窗口、7 维绝对关节/夹爪动作、7 维状态、global z-score 状态及动作归一化、状态归一化后截断至 [-5,5]、双相机各 192×256 后竖向拼接至 384×256。去噪 10 次，action shift=1、video shift=5。保留原生 FastWAM 的 CPU FP32 噪声生成后转 BF16。历史 π0.5 的 50 步窗口、delta 关节变换和设备侧噪声不适用于本权重。

语言提示遵循上游 `RobotVideoDataset.DEFAULT_PROMPT`，UMT5 长度 128；补零后的 context mask 沿用上游全 true 约定。服务预先编码本批次所有指令，再把文本编码器移到 CPU，保留原语言上下文缓存，不改变嵌入数值。

## 运行

在 Panthera-HT_RoboTwin 项目根目录使用空闲的策略 GPU、仿真 GPU 和端口，输出目录必须不存在：

```bash
/data/panghaoyun/miniconda/envs/fluxvla/bin/python \
  RoboTwin/policy/fastwam_panthera/evaluate.py \
  --episodes 30 \
  --gpu GPU-4aaecd76-ce70-c3b6-61b2-2e39061c831a \
  --sim-gpu GPU-bde2a800-d259-d9be-1065-ea76958c0606 \
  --port 18825 \
  --output work/fastwam_rollout/NEW_RUN
```

服务运行在 fluxvla conda 环境，仿真使用原 RoboTwin conda 环境。显式使用仿真 GPU 的 `cuda:0` 渲染、CPU 图像读回、32 spp、8 层光追、无 OIDN；这些设置与历史 FluxVLA 评测一致。服务退出、仿真错误或超时会保留失败日志并释放本脚本子进程，不将异常报告为成功。

完成后审计：

```bash
/data/panghaoyun/miniconda/envs/RoboTwin/bin/python \
  RoboTwin/policy/fastwam_panthera/audit.py work/fastwam_rollout/NEW_RUN
```

生成 `REPORT.md`、`audit_comparison.json` 和 `episodes.csv`，包含历史模型对照、Wilson 区间、配对统计、物理失败项计数和全部视频逐帧解码检查。`20000/` 下保存逐回合视频、动作、物理报告、配置及精确启动命令。

本次标准评测目录为 `work/fastwam_rollout/20261115_step20000_benchmark30/`。单场接入验证独立保存在 `work/fastwam_rollout/20261115_step20000_smoke/`，完整评测仍包含同一首场，并未按成绩筛选。

## 验证与依赖来源

- `check_inference.py` 使用真实 checkpoint 验证动作形状、有限性和同 seed 重复推理一致。
- `validate_integration.py` 对照上游 FastWAM 的 tokenizer、图像变换、normalizer 和文本编码器实现。检查结果及参考源码保存在 `work/fastwam_reference/`。参考代码从 `yuantianyuan01/FastWAM` 的 main 分支获取，仅用于验证。
- `compare_upstream.py` 对相同真实 checkpoint 的三个离线样本分别执行 FluxVLA 和上游 FastWAM eager 推理；本次三个样本的 32×7 归一化动作逐元素完全一致，最大误差均为 0。只在独立空闲 GPU 上运行该诊断，避免占用正在评测的模型/仿真设备。
- `download_assets.py` 下载公开的 Wan2.2-TI2V-5B 冻结组件；VAE、UMT5 和 tokenizer 大文件经官方 LFS SHA-256 校验，记录于 `checkpoints/Wan2.2-TI2V-5B/download_manifest.json`。
- 每轮 `summary.json` 记录策略代码、历史任务、仿真代码、原权重、归一化统计和场景清单的 SHA-256。

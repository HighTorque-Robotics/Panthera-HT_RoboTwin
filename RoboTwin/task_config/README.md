# Panthera 任务配置与采集验证

本目录保存 Panthera 任务采集配置，并记录任务级采集验证进度。状态更新截至 2026-09-21。

## 状态口径

- `PASS`：至少有一个测试 seed 完成规划、任务成功判定、数据保存和指令生成。
- “尚未通过”：在当前 smoke 边界内没有成功 episode；可能由规划、任务逻辑、物理稳定性或代码异常造成。
- 单条 smoke 仅用于验证采集链路连通性，不代表所有随机化 seed 或大规模采集的成功率已经验证。
- “未通过”表示在记录的限时 smoke 窗口内没有找到成功 seed，不等于已经证明任务无法完成。
- 已通过任务仍需根据成功率和随机化覆盖情况决定是否适合正式批量采集。

## 双臂采集

Panthera 双臂模式使用两台 `panthera-6dof`，动作维度为 14（每臂 6 个关节 + 1 个夹爪）。

截至 2026-11-24，52 个任务均至少成功采集过 1 条双臂 smoke，双臂任务状态为 52/52 PASS。其中 `place_a2b_quad` 和 `pick_fruit_color_plate` 是当天新增任务，目前各只做了 1 条双臂 smoke。

| 任务 | 当前现象 | 当前结论 |
| --- | --- | --- |
| `place_dual_shoes` | 保留鞋型、位置和旋转随机化；最新两组有效 episode 合计 8/16（50%），`041_shoe` 不稳定初始化单独记录 | 已通过阶段性采集，可按当前成功率批量采集 |
| `rotate_qrcode` | 保留模型、位置、旋转和场景随机化；修复放置释放阶段后，20 个成功 episode 来自 24 次随机 seed 尝试（83.3%），四种 `070_paymentsign/base0`～`base3` 均出现 | 当前回归观察已超过 60% 目标；已完成的 13 个 HDF5 全部通过有限值检查，另有 7 个后处理文件因渲染进程中断待补齐 |

`handover_mic` 已完成 Panthera 双臂正式采集验证：在不改变场景随机化的前提下，33 个随机 seed 中筛得 20 个有效 episode，并完成 20 个 HDF5、60 个视频和 20 条场景信息的文件级检查。当前 seed 筛选通过率约为 60.6%；该任务可用于阶段性批量采集，后续如调整交接策略仍需重新回归。

`open_microwave` 已完成单双臂 Panthera 闭环验证：双臂配置和单臂配置分别抽测 seed 0～9，均为 10/10 通过。修复包括绕过 Panthera 的零距离抓取覆盖、使用可达的微波炉接触点，以及沿门铰链生成累计拉动目标；物体模型随机选择和场景随机化保持不变。

其余 50 个任务都至少通过过 1 条双臂 smoke。其中 `click_alarmclock` 和 `click_bell` 在 Panthera 专用按压路径修复后完成了双臂端到端回归；此前未通过的 `place_can_basket`、`place_cans_plasticbox` 和 `put_bottles_dustbin` 已分别以 seed 17、11、17 完成端到端采集。

`lift_pot` 已通过 Panthera 双臂端到端回归。Panthera 模式仅启用锅模型 0，并将双臂抓取位置沿手指方向深入 10 mm；锅的 XY 位置与旋转随机化仍保留。锅模型 1 的锅柄更低，当前侧向预抓取会使 Panthera 左臂第 4 关节到达约 1.6000 rad 上限，直接进入最终位姿还会推撞锅体，因此暂不用于 Panthera 采集。该限制不影响其他 embodiment 的原始模型随机逻辑。

此前重点验证的双臂协调任务中，`grab_roller`、`handover_block`、`hanging_mug`、`handover_mic`、`lift_pot`、`pick_dual_bottles`、`place_cans_plasticbox`、`put_bottles_dustbin`、`stack_bowls_three` 和 `place_dual_shoes` 已通过。仓库没有独立的“协调任务”标签，这里的分类依据任务语义和左右臂动作序列。

## 单臂采集

单臂模式只初始化一台居中的 `panthera-6dof`，动作维度为 7（6 个关节 + 1 个夹爪）。当前代码允许对 `script/collect_data.py` 中明确登记的 34 个单臂语义任务使用 `<task>_panthera_single` 配置名。

截至 2026-11-24，34 个单臂任务均已执行过 smoke，34 个均至少成功采集过 1 条单臂数据。当前没有单臂尚未通过任务：

| 任务 | 当前现象 | 当前结论 |
| --- | --- | --- |

`adjust_bottle` 已完成 5 条单臂完整采集与文件级检查；`click_alarmclock`、`click_bell`、`place_phone_stand` 和 `open_microwave` 的单臂回归也已通过。`rotate_qrcode` 的单臂和双臂配置现均已通过 smoke。

`place_a2b_quad` 每回合从完整水果库（苹果、梨、橙、柠檬、菠萝、桃、草莓，共 9 个模型）随机选两种不同水果。将 A 放在 B 的上、下、左或右侧（桌面 XY 平面），沿用 13 cm 的目标偏移；语言指令按同一方向生成。放置成功后，执行臂保持夹爪张开，竖直撤离 6 cm，再平滑回到关节零位并保持 0.4 秒。回程写入密集轨迹、HDF5 和视频；结束时同时检查水果方位及实际关节回零误差（每关节不超过 0.01 rad）。原 `place_a2b_left` 和 `place_a2b_right` 保持原物体集合。

`pick_fruit_color_plate` 将指定水果放上指定颜色的盘子。每回合七种水果各一个，黄、绿、白三个盘子各一个；十个物体的 XY 坐标按种子随机生成，摆放时预留间距。每条指令只搬运一种水果；先沿世界 Z 抬升，再直接横移到盘心，最后下降释放。高度由路线净空决定。以抓稳时的水果原点 Z 为基准，逐物理步检查抬升、横移和下降期间的实际峰值：草莓不超过 7 cm，其他水果不超过 12 cm。超过预算的布局换种子，不强行压低越障轨迹；成功样本记录 `measured_carry_peak_rise_m`。放稳并撤离后，执行臂按关节轨迹回到配置的 `homestate`，回程连同末尾 0.4 秒保持一起录入数据。从抓取到回零结束逐物理步检查接触冲量（阈值 1e-6 N·s）：任一机械臂连杆或目标水果碰到非目标水果均淘汰，夹指碰桌也淘汰；除桌面支撑外，仅允许下降及之后目标水果接触目标盘。验收要求水果仍在目标盘中心区域且接触盘面、夹爪张开，各臂实际关节距零位均不超过 0.01 rad。2026-11-25 对 episode2 的 seed=3 回归通过，旧版 episode2（保存 seed=3）检测到搬运碰白盘，建议从旧数据集中剔除。规划和采集回放均执行接触检查，成功样本在 `scene_info.json` 中记录检查步数。其他随机布局仍可能因规划不可达而跳过 seed。两个水果任务在重新下载通用资产后都需要运行 `python script/patch_fruit_assets.py` 补齐抓取元数据。旧版杂物/竖盘及旧碰撞轨迹数据应与新数据分开保存。

## 完整配置状态索引

双臂 `PASS`（52）：

```text
adjust_bottle, beat_block_hammer, blocks_ranking_rgb, blocks_ranking_size,
click_alarmclock, click_bell, dump_bin_bigbin, grab_roller, handover_block, handover_mic, open_microwave,
hanging_mug, lift_pot, move_can_pot, move_pillbottle_pad, move_playingcard_away,
move_stapler_pad, open_laptop, pick_diverse_bottles, pick_dual_bottles, pick_fruit_color_plate,
place_a2b_left, place_a2b_quad, place_a2b_right, place_bread_basket, place_bread_skillet,
place_burger_fries, place_can_basket, place_cans_plasticbox,
place_container_plate, place_empty_cup, place_fan, place_mouse_pad,
place_object_basket, place_object_scale, place_object_stand, place_phone_stand,
place_shoe, place_dual_shoes, press_stapler, put_bottles_dustbin, put_object_cabinet, rotate_qrcode, scan_object,
shake_bottle, shake_bottle_horizontally, stack_blocks_three, stack_blocks_two,
stack_bowls_three, stack_bowls_two, stamp_seal, turn_switch
```

双臂尚未通过（0）：

```text
（无）
```

单臂 `PASS`（34）：

```text
adjust_bottle, beat_block_hammer, blocks_ranking_rgb, blocks_ranking_size, open_microwave,
click_alarmclock, click_bell, move_can_pot, move_pillbottle_pad,
move_playingcard_away, move_stapler_pad, open_laptop, pick_fruit_color_plate, place_a2b_left,
place_a2b_quad, place_a2b_right, place_container_plate, place_empty_cup, place_fan,
place_mouse_pad, place_object_scale, place_object_stand, place_phone_stand,
place_shoe, press_stapler, rotate_qrcode, shake_bottle,
shake_bottle_horizontally, stack_blocks_three, stack_blocks_two,
stack_bowls_three, stack_bowls_two, stamp_seal, turn_switch
```

单臂尚未通过（0）：

```text
（无）
```

## 配置命名与生成边界

- 双臂配置：`<task>_panthera.yml`。
- 单臂配置入口：`<task>_panthera_single`。
- 对已登记的单臂任务，采集入口会从对应的 `<task>_panthera.yml` 派生单臂配置，统一设置 `arm_mode: single` 和单个 Panthera embodiment；不需要为每个任务复制一份内容相同的 YAML。
- 只有确实需要覆盖基础参数的任务才应保留显式 `*_panthera_single.yml`，避免重复配置。
- `adjust_bottle_panthera_single.yml` 是保留的显式单臂采集配置，记录该任务已经实测的单臂 smoke 参数。

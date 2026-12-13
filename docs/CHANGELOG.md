# 变更日志 (Changelog)

> 本文件记录 f1opt 系统的优化迭代历史。每次迭代都有可验证的提升。

## 2026-12 优化迭代

### v1.6.23：保真度门禁修正 + 排序目标校准层 + 全站遥测重建

三件事，前两件是代码，第三件是数据。

**1. 修 `eval_setup_sim` 的保真度门禁（真 bug）**

门禁量的是「网络对仿真器的保真度」，却调的是 `predict_delta_s` —— **该接口含
真实圈速校准层**。而校准层的作用恰恰是刻意偏离仿真器去贴近真实圈速，拿它量保真度
等于用改过的答案对标准答案。v1.6.16 引入校准层时没同步改这里，从那以后门禁一直在
误报：同一份数据下，同一模型被算成 **992 ms（FAIL）**，改用 `sim_delta_s`（纯仿真
差分）后是 **80.28 ms（PASS）**。现在三处预测一律走 `sim_delta_s`，默认点零偏差那条
仍用上线口径 `predict_delta_s`（那是在验契约，不是验保真度）。

副作用：门禁从此可以跨数据集、跨校准版本比较，重训不会再必然误报。

**2. 真实校准层改用成对排序目标（`--objective rank`）**

评测口径是「同队同会话两套调教谁更快」，而训练是岭回归拟合圈速残差 —— 训练与考核
不是一件事。新增成对 logistic（RankNet）拟合，默认仍是 `ridge`，行为不变。

| 指标（1872 样本 / 4029 对） | ridge | rank |
|---|---|---|
| 同集 5 折配对 | 59.8% | **62.6%** |
| 留一赛道配对 | — | **62.1%**（95% 区间 60.6–63.6，19/24 站 >55%） |
| 2025 干 → 2026 干 | 55.5%※ | 50.0%（**退化到随机**） |
| 2026 干 → 2025 干 | 51.0%※ | 49.0% |

※ 跨年两项的 ridge 值取自 1837 样本的旧一轮实测（当前数据未重跑 ridge 全量），
仅作量级参考。

**已知代价：跨年外推失效（双向都掉到随机）。** 排序目标只用会话内相对信息，丢掉了
跨年可迁移的绝对量级。生产路径只跑 2026，但这是明确的退步，记在这里不掩饰。

**4. 修自动更新工作流的训练命令（防止覆盖）**

`.github/workflows/setup-laps.yml` 里 `train_real_lap_model.py` 没传 `--objective`，
而该工作流会用产物覆盖仓库里的 `real_lap_calibration.json` —— 首次推送后 5 分钟就被
它用 ridge 覆盖回去了（实测生成的是 59.8% 的岭回归版）。现已显式加 `--objective rank`。

**3. 遥测补齐到全站 23/23，重训调教性能网络**

补齐 Qatar / Abu Dhabi（2026 沙特站已被官方取消，上游无此站）。

| | 旧 | 新 |
|---|---|---|
| 干净圈 | 19,459 | **21,445** |
| 逐弯样本 | 314,891 | **346,667** |
| 覆盖赛道 | 21 | **23** |
| 手写推定锚点 | 5 站 | **1 站**（仅 jeddah） |

重训的 `setup_sim_nn`（每站采样 400→600、调优区间权重 3→4）：

| 指标 | 旧模型 | 新模型 |
|---|---|---|
| 局部新鲜样本 MAE | 80.28 ms | **66.40 ms**（−17%） |
| 全量程 MAE | 134.03 ms | 143.23 ms |
| 方向一致率 | 0.996 | **1.000** |
| 成对排序（10~100ms） | 0.818 | 0.794 |

**真实权衡**：绝对精度和方向一致性变好，但小差距（10~100 ms）的排序能力略降 ~2.4pp。
换随机种子（20261102 / 20261103）复测结论一致，不是噪声。考虑到 MAE 已经 66~80 ms，
要求它分辨 10 ms 级差异本就在噪声底噪里，此项按「更准的绝对量级」取舍。

端到端（24 赛道 × 5 场景，走 `generate_suggestion` 真实路径）：

| 指标 | 1.6.22 | 1.6.23 |
|---|---|---|
| 采纳率 | 88.3% | **95.8%** |
| 模型采纳步数 | 4.58 | 3.08 |
| p90 承诺收益 | 435.6 ms | **373.2 ms** |

**遗留未修**（本版不动）：`mean_sim_moves 3.08 > 3.0`、`p90_gain_ms 373 > 200` 两项
门禁仍不达标——前者是既有上限口径问题，后者是代理模型收益本就偏高，需要单独立项。

**踩坑记录（供后续维护）**：`build_corner_dataset.py --max-laps` 默认 120，会给每站
上千圈砍到 120 圈（45,056 逐弯样本 = 2,198 圈），锚点随之算偏。重建数据集必须显式
给大值（如 `--max-laps 5000`）。

---

## 2026-11 优化迭代

### v1.6.20：界面 4 套布局（换骨架，功能零改动）

v1.6.19 换的是「皮」（配色），这版换「骨架」—— 每张卡片放在哪一栏、栏有多宽。
顶部栏左侧 4 个线框图标一键切换，选择记在 `localStorage`。

- **4 套布局**
  - `classic` 经典三栏（默认）：赛道与遥测 ｜ 参数与反馈 ｜ 建议与历史，与旧版完全一致；
  - `cockpit` 驾驶舱：左栏收窄成 272px 的仪表柱（选赛道 + 8 项遥测竖排），
    中栏放最宽的赛道图，右栏是参数 / 建议 / 历史 —— 视线「仪表 → 赛道 → 调教」横扫；
  - `workbench` 工作台：左右对分，左「输入」（选赛道、20 项参数、反馈）、
    右「输出」（遥测、赛道图、建议、历史），改一处参数立刻在右边看建议怎么变；
  - `flow` 流程单列：1120px 居中单列，按真实操作顺序竖排
    选赛道 → 录反馈 → 看遥测 → 调参数 → 出建议 → 迭代历史，适合首次上手与投影演示。
- **实现：移动 DOM，不用 `grid-template-areas`**
  - 先按 areas 做过一版，但 grid 的行高由该行最高的卡片决定。建议报告常驻
    1400px 以上（20 行表格），一旦与别的卡片同行，同列其它卡片就被顶开几百像素
    —— 实测 workbench 的「反馈摘要」被推到 `y=2429`，中间一片空白。
  - 改为 `arrangeCards()` 直接 `appendChild` 到目标栏：每栏仍是 flex 纵向堆叠，
    天然不留空档。切换是幂等的，事件监听器跟着元素走，不受影响。
  - 空栏（workbench 的中间栏）加 `.is-empty` 收起，否则会白占一列宽度。
- **顺手修掉三个既有缺陷**
  - **页面常年能横向滚约 460px**：顶栏扫描线用 `translateX(400%)` 跑到 4 倍栏宽外，
    它的溢出区域被算进 `scrollWidth`。`scrollWidth` 实测 2058 / `clientWidth` 1594。
    给 `.topbar` 加 `overflow: hidden`，回到 1:1。
  - **卡片标题被挤成两行**：驾驶舱左栏 272px 下，「实时遥测」被压成「实时 / 遥测」。
    `.card-head h2` 加 `flex-shrink: 0; white-space: nowrap`，头部允许整体换行。
  - **赛道图在宽栏里像「画中画」**：`.track-svg-box` 写死 `max-width: 800px`，
    容器更宽时两侧露出比卡片更深的底色。`.track-map-wrap` 改用 `var(--track-bg)`，
    并与 SVG 画布同色；驾驶舱 / 工作台放开满宽。
- **参数面板留白**：`min-height` 从 320 降到 200 —— 只有 2 项的「空气动力学」
  页签下面原本空出 200px。
- **测试**：新增 `tests/test_ui_layout.py`（13 项）—— 三处布局 id 列表一致、
  每套布局摆满 7 张卡片且不重复、卡片选择器在 HTML 里真实存在、
  classic 不得有任何重排规则（保证「不选布局 = 原页面」）。当前 **2,262 项**。

### v1.6.19：界面 4 套主题（可热切换，功能零改动）

面板此前只有一套写死的深色皮肤。这版把颜色从 1711 行 CSS 里抽成变量，
做成 4 个可实时切换的版本，顶部栏一键切换、刷新后记住选择。

- **4 个版本**
  - `broadcast` 转播（默认）：深黑蓝 + F1 红 + 数据青，原有视觉不动；
  - `pitwall` 维修区：白底工程台 + 深红 + 深青，配 32px 网格底纹，
    白天/强光/投影下比深色清楚得多；
  - `carbon` 碳纤维：纯黑 + 荧光黄绿 + 白色数据，圆角收小到 4px，硬核机械感；
  - `nightrace` 夜景：深蓝紫 + 品红 + 青，带径向霓虹光晕。
- **实现方式：只换变量，不碰布局**
  - `style.css` 里 20 余处硬编码颜色（顶栏/遮罩/Toast 背景、按钮 hover 渐变、
    语义分组左边框、数据色描边）抽成 CSS 变量，`themes.css` 按主题整段覆盖。
  - 因此赛道图、遥测、20 项调教、反馈弹窗、建议报告、迭代历史的结构与交互
    一条没改 —— 换主题不会改变任何一个功能的行为。
- **赛道图 SVG 跟随主题**
  - 24 个 SVG 里的 `#0d0d12`/`#3a3e48`/`#9494a8` 等字面量改为
    `var(--track-*, 原值)`。SVG 由 `innerHTML` 内联进页面，页面级变量直接生效，
    浅色主题下赛道图不再是「黑方块」。
  - `scripts/gen_real_tracks.py` 与 `scripts/sync_svg_markers.py` 的模板/正则
    同步更新，重新生成赛道图不会把变量改回硬编码。
- **不闪屏**：`index.html` 首屏内联脚本先落地 `localStorage` 里的主题，
  浅色主题不会先渲染成深色再跳变。
- **顺手修掉一个既有缺陷：调教参数 6 大类 tab 塌缩成「UNDEFINED」**
  - `/api/v1/setup/fields` 的类别字段是 `category`（中文类别名），前端
    `loadSetupFields` 却还在读 `f.group` —— 20 项的 `group` 全是 `undefined`，
    `groupSetupFieldsByGroup` 把它们塞进同一个 `"undefined"` 键，面板顶部
    只剩一个「UNDEFINED 20」页签：6 大类分组静默失效，所有参数挤在一页。
  - 改为 `f.category || f.group || "其他"`，恢复为 空气动力学 2 / 变速箱 2 /
    悬挂几何 4 / 悬挂 6 / 刹车 2 / 轮胎 4。参数面板同时给 `min-height`，
    避免页签间高度差 3 倍时卡片剧烈跳动。
  - 新增 `tests/test_ui_field_contract.py`：后端每个字段必须有非空 `category`、
    类别数 ≥ 5、20 项齐全；前端映射必须读 `f.category`。
- **测试**：新增 `tests/test_ui_theme.py`（三处主题 id 列表一致性、每套主题的
  必备变量完整性、WCAG 对比度 —— 正文 ≥7:1 / 主色按钮与数据色 ≥3:1、
  主色不得硬编码、主题变量必须存在于 :root）；另有 5 项字段契约测试。
  当前 **2,244 项**。

### v1.6.18：「双击没反应」的两个真原因（GUI 子系统 + 缓存覆盖语料）

用户反馈便携包双击后打不开。查下来不是崩溃，是**两个都不出声**的问题。

- **exe 是 GUI 子系统（`--windows-console-mode=disable`），双击后没有任何反馈**
  - 首次启动要解压 3–10 秒，这期间桌面一片安静；真出错（端口占用、被杀软拦）
    连一句话都不显示。用户看到的只有「双击没反应」。
  - 改为 `--windows-console-mode=force`：双击就是一个实时日志窗口，内容就是
    启动进度、遥测监听、每个请求一行。关窗口 = 停程序，语义直观。
- **CLI 只往控制台写日志，图形化启动时等于写进了黑洞**
  - 新增 `<数据目录>/logs/f1opt.log`（`RotatingFileHandler`，2 MB × 3），
    控制台与文件双通道；写不了（只读目录/权限不足）时静默退回仅控制台，
    绝不因日志失败而启动失败。启动横幅里直接打印日志路径。
- **启动器重写（`assets/一键启动-便携版.bat`）**
  - 旧版 `start /b` 让服务依附启动器控制台：启动器一退出，服务跟着消失，
    浏览器刚打开就「打不开」——这是上一轮我自己引入的坑。
  - 改为**前台运行** exe：窗口即日志窗口，没有游离进程，也不再有生命周期问题。
  - 已在运行（health 200）时直接开面板，不会起第二个实例。
  - 文件**保持纯 ASCII**：cmd.exe 按固定块读批处理，多字节字符跨块会被切断，
    实测 UTF-8 与 GBK 都会把某几行拆坏（`'装目录：...' 不是内部或外部命令`）。
    中文全部交给程序自己的控制台输出，那里走 Windows 控制台 API，不受代码页影响。
- **修缓存覆盖语料（比 1.6.17 的元数据问题更上游）**
  - `setup-laps.yml` 早先把 `f1laps_setups.jsonl` 一并放进 Actions cache，
    恢复时会用上一次 run 的旧快照覆盖仓库里已提交的语料：480 行被抹掉
    `game_year`/`surface`，2026 干地样本归零，跨年检验再次静默不跑，
    而这一切以一次「正常」的数据提交落库。改为**只缓存 `_fetch_state.json`**。
  - 抓取脚本新增 `--normalize`（自愈：补元数据 + 按 URL 去重）与 `--verify`
    （缺字段/重复 URL 即非零退出）；收尾自动 normalize，工作流在提交前跑 verify。
    脏数据从此是**显式失败**，不再是指标悄悄下滑。
- 测试：新增 `tests/test_cli_logging.py`（日志文件生成、不可写目录退化、
  日志随数据目录走）；语料/权重不变量测试沿用 1.6.17。当前 **2,211 项**。

### v1.6.17：语料扩到 2,538 条 + 补齐年份元数据（指标回落是「变准」，不是「变差」）

- **数据扩容 1,884 → 2,538 条 / 24 站**（+654，每站 32–100 条）：云端 `Setup Laps`
  增量续抓（有了 `_fetch_state.json` 后不再重抓已知条目）。入模 **1,667 条**
  （2024 版 871 条整版跳过），配对 **3,188 对**。
- **修数据卫生（本版最重要的一条）**：最早 480 条的 `source_url` 全在 `/f1-26/`
  下、`conditions` 全是 `dry`，但记录里没有 `game_year`/`surface` 字段。后果有两个，
  而且都是「看不见」的：
  - 去混淆是**按年份分组**去均值，这 480 条自成一个 `None` 组成了一轮 —— 等于给
    K 折指标加了分组水分；
  - 跨年检验要按 `game_year` 取「2026 干」样本，取不到 → **整项静默不跑**，
    报告上只少了一行，很容易被读成「本轮没做这项检验」。
  修法：`normalize_meta()` 从 `source_url` 的 `/f1-NN/` 反推年份、从 `conditions`
  取干湿，放在 `load_rows` 入口统一执行（不只补这一份数据）；`f1laps_setups.jsonl`
  同步回填 480 行，并新增测试锁住「每行都必须有年份与干湿」。
- **复跑指标（口径变准，数值略降，仿真基线同步下移）**：
  - 同队同会话配对 **58.6%**（仿真 48.1%，3,188 对），增益 +10.5%
  - 留一赛道 **59.1%**（95% [57.4%, 60.8%]，18/24 站 >55%）—— 与 5 折几乎重合，
    说明没有折结构水分
  - 跨年 2025 干 → 2026 干 **57.4%**（626 对）；反向 2026 → 2025 仅 **50.9%**，
    即外推是**单向**的，别把「新→旧」也当成立
  - 跨切面 2025 干→湿 **55.5%**（482 对）、2026 干→湿 **54.4%**（240 对）
  - 逐站权重生效后融合 **58.4%**
- 逐站权重（18 站 0.9 / 3 站 0.45 / 3 站归零）：减半 melbourne 54.0%、
  montreal 52.9%、silverstone 50.3%；归零 hungaroring 43.9%、madrid 50.0%、
  shanghai 48.3%。权重与面板显示的准确率现在严格一一对应（≤50% 一律归零且不显示）。
- 版本号 1.6.16 → **1.6.17**。1.6.16 的便携包是在 1,884 条语料上构建的，
  模型已换代，故重新发版。

### v1.6.16：真实圈速校准从「拟合仿真器」变成「真的学到规律」

上一轮查出：`setup_sim_eval.json` 的 `real_setup_laps: 0`、`telemetry_surrogate.json` 的
`lap_head.available: false`，480 条真实配对上的站内中位 Spearman ρ = **−0.0219** ——
神经网络学得很好，但学的是**项目自己写的仿真器**。本轮把外部真值这一层做通。

- **数据扩样 480 → 1,884 条 / 24 站**（每站 32–100，中位 80）
  - `fetch_setup_laps.py` 从单年版干地升级为 **6 切面**（F1 26/25/24 × 干/湿）；
    2026 版面每站只展示 20 条且 `?page=` / `?offset=` / `?session=` 全部无效，
    多切面是唯一合规的扩样路径。
  - **修掉湿地全 404**：`/f1-26/setups/<track>/wet/<uuid>/` 一律 404 —— `wet` 只是
    列表页的筛选视图，详情页 URL 与干湿无关；`surface` 改以页面 `Conditions` 字段为准。
  - **修掉 `--max-minutes` 到点崩溃**：`_save_state(state)` 少传 `state_file`，
    时间预算触发的分支必抛 `TypeError`（分片跑到 28 分钟就丢 state）。
  - **版本隔离**：F1 24 有 458/460 条参数越出当前滑杆（后离地 40~83 vs 40~60、
    后倾角 −2.2~−1.2 vs −2.0~−1.0）。这类差异是版本区间不同、不是脏数据，裁剪或
    按比例映射会给该年度注入系统偏移，因此**整版跳过**并记 `version_incompatible:2024`
    （此前是逐条 `out_of_slider_range`，报告里只看到一个数字，看不出是整版不兼容）。

- **评估口径：改为「同队同会话配对」（本轮最关键的一次纠正）**
  - 站内混比把 1~2 s 的车手差距混进来，把 0.3~0.9 s 的调教信号压成噪声：
    同一模型混比 **50.5%**、配对 **60.5%**。用错口径会把「有效」直接判成「无效」，
    这正是上一轮得出「模型无效」结论的原因之一。
  - **修掉并列计分**：预测相等时原来按「i 更慢」判错，等于给恒定预测的退化模型
    白送一个偏向数据文件顺序的准确率 —— 实测让 λ→∞ 的退化解刷到 63.0% 的最高分
    （配对数里 63.8% 是先出现的更慢）。改为 AUC 式**记半分**。

- **模型结构：大 λ + 尺度校准**
  - λ 网格从 `1e0…3e2` 扩到 `1e0…1e7`：原来一路选到网格边缘 300 就停（53.7%），
    平台值实际在 1e4~1e6（62%）。λ 大 = 系数整体趋近 0 = **只保留稳健的边际方向**，
    对强共线的 20 个调教参数来说恰恰是泛化最好的解。选参改为在最优平台（±0.002）
    内取**更小**的 λ，不依赖「最优恰好落在边缘」。
  - λ=3e5 时系数只有 0.003 s 量级：排序全对，但拿去和仿真融合等于把这一路静音。
    新增**逐站等比尺度校准**到标准差 0.40 s —— 等比不改变任何排序，只把「打分」
    翻译回「秒」，报告里的「快多少秒」才有物理意义。
  - **移除逐站融合权重覆盖**：逐站最优点是在同一份留出预测上挑出来的（拿测试集调参），
    只带来 ±0.1% 的池化收益却引入明显方差。改为全站统一权重。
  - 融合权重在**校准后的同一量纲**上选，否则 `w` 代表的是「谁的数值大」而不是信任比例。

- **逐站权重按该站准确率派生 + 面板改显示准确率**
  - 学不动的站不该继续按 0.9 融合。新增 `_weight_for_track`：`acc≥55%` 用满权重、
    `50%~55%`（严格大于 50%）减半、`≤50%` 归零退回纯仿真。这是**事先固定的单调映射**，
    不看该站挑中哪套调教，因此不属于「在留出集上调参」。实测 24 站：20 站 0.9、
    2 站 0.45（montreal 53.2%、singapore 52.8%）、2 站归零（hungaroring 43.4%，114 对，
    显著低于随机；shanghai 恰好 50.0%）。逐站权重生效后整体融合配对准确率 **62.2%**
    （均匀 0.9 时为 62.0%）。
  - 边界取不到等号（`acc == 0.50` 归零）是刻意的：引擎侧把「≤50%」当成没有可用精度
    而不对外显示准确率，若训练侧仍给半权重，就会出现「有权重、没准确率」的自相矛盾
    —— 修前 shanghai 正好踩在这个缝上（权重 0.45 / 面板无准确率）。
  - 融合准确率 `62.2%` 不再靠手算：`train_real_lap_model.py` 输出
    `metrics.blend_matched_acc` 与报告表格行，云端每次重训都会打印。
  - `real_lap_calibration.json` 新增 `track_accuracy` / `track_pairs`；
    `SetupSimModel.real_accuracy_for()` 对外暴露逐站准确率，`<0.5` 视为无精度。
  - 面板徽标从「真实校准 90%」改成「真实校准 **59% 准**」：`weight: 0.9` 是
    「9 成听真实数据」，不是「9 成准」，原文案会被读成准确率。hover 里两者都给。

- **`sim_refine` 新增方向保护（本轮暴露的真实体验缺陷）**
  - 校准层尺度对齐后模型第一次具备实际影响力，随即暴露：同一症状在 strength=1 与
    strength=3 下给出**互斥**的调教方向（气动 ↔ 机械），用户看到的是「我把问题描述得
    更严重，系统反而把前翼调小了」。
  - 规则引擎的符号来自第一性关系（转向不足 → 前翼加大），模型是约 60% 准确率的统计
    平均，不该有权力否决前者。新增 `_blocks_direction`：`delta0` 里已定符号的参数
    不允许被翻转或归零，模型只能同号调幅度；`delta0` 为 0 的参数仍可自由引入
    （保留「发现规则遗漏因素」的能力）。

- **新增 `scripts/eval_real_lap_model.py`（零泄漏验收，与训练分开跑）**
  - 留一赛道：该站完全不参与训练，只用赛道特征外推 → **60.9%**
    （95% 区间 59.0%–62.7%，24 站里 21 站 >55%）。
  - 同集 5 折 60.5% 与留一赛道几乎重合 → K 折里没有折结构带来的水分。
  - 跨年 2025→2026 **57.4%**；跨切面 2025 干→湿 **57.0%**。
  - 结论：模型学到的是「前翼效应随 `aero_index / fast_share` 连续变化」这类可外推到
    新赛道的规律，不是记住了哪一站该用哪套调教。

- **修掉一条一直"假绿"的测试**
  - `test_increasing_strength_increases_delta_magnitude` 断言 `sum|setup_delta|` 随强度
    单调。旧模型量级只有 0.003 s，`sim_refine` 的 20 ms 接受阈值永远达不到、优化器
    实际什么都没做，两轮输出恰好逐位相同，于是以 0 差值通过。
  - 优化器真正生效后该断言失效 —— 失效的是「总幅度单调」这个前提（`holistic_coherence`
    的机械抓地收口按设计会做**等量置换**、总预算守恒），不是「强度生效」这个业务契约。
    改为两层判据：① `dx.front_grip_req` 在 strength=3 时必须是 strength=1 的 ~3 倍
    （反馈被消费的硬证据）；② 总改动幅度不得缩水到 95% 以下。

- **验证**：`pytest` **2195 passed / 3 skipped**（跳过项需真实遥测目录）；
  `audit_full_flow.py` **31/31 PASS**，建议生成均值 **59 ms**（57–61 ms）、启动 859 ms；
  落盘模型运行时配对准确率 real 分支 61.2% / 融合后 **62.0%**，默认调教预测恒为 0。

### v1.6.15：车手风格定向（第二层）+ 修「风格样本第 2 圈起静默不落库」

- **发现（风格功能此前是"看起来有、实际没有"）**：
  - `app.py` 风格落库用 12 维已存向量去配 `new_vec[:11]` 并带 `strict=True`，
    第 2 圈起必抛 `ValueError`，被外层 `except` 吞掉 → 赛道记录只剩 1 条、
    `sample_count` 永远停在 1；而「样本 ≥3 圈才启用」的闸门因此**从未打开过**。
    改为两边都取 `[:11]` 混合、再追加一致性维。回归：`test_lap_writer_e2e.py`
    的 `test_multiple_laps_accumulate_style_samples`（连跑 3 圈断言 3 条记录 / 3 样本）。
  - 原 `gain_for_style` 只调幅度：诊断没动的参数乘多少仍是 0，顶到 `max_delta`
    的参数乘 1.25 仍被夹回。实测 6 条风格规则里 4 条在 24 站上**零影响**。
- **改动：新增离散风格动作层（`style_trims`）**
  - `domain/style_coefficients.py`：`StyleTrim` + `_TRIM_RULES`，把明显偏离中性的
    风格维度映射成 ±1 档动作（前翼 / 防倾杆+悬挂 / 刹车压力 / 差速器 / 四轮胎压），
    同参数被多条规则命中只认领一次，绝不叠成 2 档。
  - `engine.apply_style_targeting()`：逐条用调教性能 NN 评估圈速代价，按
    `风格强度/代价` 排序后装进 **25 ms** 预算；单条代价超出 **±30 ms** 可信区间
    直接拒绝；**叠在已采纳结果上**逐条累加（不再互相覆盖）；组合后再校验一次。
  - 风格倍数改为作用在**已对齐到档位**的步长上（`compute_setup_delta`），
    否则饱和参数完全感受不到风格。
  - 结果写进 `holistic.style_targeting`：`applied` / `rejected` / `cost_ms` /
    `budget_ms` / `survived`；"无诊断不改车"契约不变（`is_zero_dx` 时整层跳过）。
  - 面板报告新增「风格定向」一段：采纳了哪几项、让出多少圈速、哪些没采纳及原因
    （此前只有顶部徽标，用户看不到建议里哪几项来自风格）。
- **验证（本地 + 云端同口径）**：
  - `eval_style_targeting.py`（24 赛道 × 5 场景 × 3 风格）：rough / aggressive
    **有效改变率 100% / 组合存活 100%**；代价 p90 **+4.7 ms / −8.0 ms**
    （最大值 +16.3 ms，预算 25 ms）；覆盖 **3** 个风格维度；违规 / 静默 **0**，门禁 PASS。
  - `audit_full_flow.py`（新增，只走 HTTP + UDP 帧的真实路径）：31/31 PASS，
    含「3 圈 → 风格样本 3 → 建议含风格定向 → 清空风格后同反馈建议相差 4 项胎压」。
  - `eval_usage_flow.py`：生效率 100% / 采纳率 100% / 记账中位 110.0 ms /
    模型 1.9 步 / 违规 0，门禁 PASS（风格层未破坏原有收益口径）。
  - `ui_audit.py`（真人式点击）：22/22 PASS，报告含风格定向段、无 console/page error。
  - `pytest`：2183 collected / **2180 passed / 3 skipped**（跳过项需真实遥测目录）。
- **同时修掉三处「用户可见但不随版本更新」的旧值**：
  - 面板页脚写死 `F1OPT v1.0.0`（一路发到 v1.6.14 都没变）→ 改由 `/` 路由按
    `setup_tuner.__version__` 替换，并加回归测试锁定「页面版本 == 包版本」。
  - 调教区 `aria-label` 仍写「21 项参数」（实际 20 项）→ 与注释、schema 一并更正。
  - 页脚「数据基准：F1 25 / 24 赛道 · 21 调教参数 · 15 症状模型」→ 更正为
    F1 2026 / 20 项参数 / 22 类症状（面板页脚是用户最先看到的元信息）。
- **文档纠偏**：`docs/使用方法.md` 重写为当前面板 + REST API 的真实用法
  （旧版写的 `f1opt feedback/search/predict/serve` 子命令、`F1OPT_LLM_*` 配置、
  `model_type` 之外的旧参数均已不存在）；赛道 ID 清单按 `ALL_TRACKS` 实际 24 站更正。

### v1.6.14：逐赛道标签标准化（修 v1.6.12 留下的局部误差劣化）
- **问题**：v1.6.12 把覆盖从 13 站扩到 24 站后，`fresh_local_mae` 从 44.46 劣化到
  **72.55 ms**（门禁 ≤120 仍 PASS，但决策区精度明显变差）。原因是 5 条几何推定
  赛道的标签量级与遥测锚定赛道不同尺度，而输出缩放只有**一对全局** mean/std ——
  隐层容量被迫先学「这是哪条赛道」，站内几十毫秒的差异被压成 z 上很窄一段。
- **改动（训练端 + 推理端成对）**：
  - `scripts/train_setup_sim_nn.py`：标签改为**逐赛道 z-score**
    （每站 mean/std 只用训练集统计），产物新增 `y_mean_by_track` /
    `y_scale_by_track` 与 `metrics.output_scaling`；全局一对保留为兜底。
  - `setup_tuner/engine/setup_sim.py`：新增 `output_scale(track_id)`，
    推理按该赛道还原；缺字段时退回全局口径（旧模型仍可加载，不静默降级）。
  - 训练脚本新增 `--dataset` / `--meta`，便于用合成数据做端到端回归测试。
- **为什么决策不受影响**：优化器只比较**同赛道**候选，报告再做差分校准
  （默认点恒 0、任意两套调教差值不变）—— 缩放只是坐标系，不改排序。
- **回归测试**：`tests/test_setup_sim_per_track_scale.py`（4 条）锁定
  「逐站标定真的不同」「解码口径 `z·s+m`」「默认点仍为 0」「旧模型走全局兜底」。
- **验证**：见下方「v1.6.14 重训结果」，数字由云端重训自动写入包内评测报告。

**v1.6.14 重训结果（云端，2026-11-03）**

| 指标 | v1.6.13（全局缩放） | v1.6.14（逐赛道） | 变化 |
|---|---|---|---|
| 验证 MAE | 98.16 ms | **76.93 ms** | −21.6% |
| 近最优局部 MAE（训练集口径） | 86.13 ms | **54.28 ms** | −37.0% |
| fresh_local_mae（未见过样本） | 72.55 ms | **61.94 ms** | −14.6% |
| fresh_wide_mae | 183.83 ms | **112.68 ms** | −38.7% |
| 成对排序 `pairwise_acc` | 75.44% | **80.52%** | +5.1pt |
| 30–100ms 区间排序 | 80.57% | **85.59%** | +5.0pt |
| 方向一致率 | 99.76% | **100%** | +0.24pt |
| 默认点原始偏置（校准前） | 59.45 ms | **38.55 ms** | −35.2% |

使用流程（24 赛道 × 5 场景）全部门禁 PASS：生效率 100%、采纳率 100%、
记账收益中位 **110.0 ms**（p90 116.4）、模型平均只加 **1.9 步**（v1.6.13 为 2.0）、
越界 / 胎压不对称 / 无输入改车均为 0。

### v1.6.13：收益按「可信上限」记账 + 门禁口径修正（2026-11-03）
- **发现（不是精度问题，是量级失真）**：v1.6.12 线上模型在真实使用路径上
  单步就能报出 −216.4 ms（monza 后外倾角 −0.1°），monaco 前束角 0.01°×3
  连报 −25.9 ms×3。代理模型「差值方向可信、绝对量级不可信」是既有结论，
  但接受判据只有下限（每步 ≥20ms），于是收益一路累加到 0.7~0.9 s。
- **优化器加三道上限**（`sim_optimizer`）：
  - `_MAX_STEP_GAIN_S = 80ms`：单步记账上限（方向保留、量级封顶）；
  - `_MAX_TOTAL_GAIN_S = 120ms`：单次建议累计上限，**首步也计入**；
  - `_MAX_MOVES = 3`：一次建议最多再采纳 3 步（可归因，别让车手改 8 处）。
  - 报告同时保留 `raw_gain_ms`（模型原始预测）与 `gain_ms`（记账值），
    被截断的步骤在采纳轨迹里显式标注。
- **门禁口径修正**：`mean_changed_params ≤ 4` 换成 `mean_sim_moves ≤ 3`。
  前者统计整条建议的改动条数，而规则层的 `_CHANGE_BUDGET` 就占 8~12 项 ——
  拿它当门禁等于用规则层否决模型，实测每轮重训必然红（8.05 > 4）。
- **改动预算排序修复**：`holistic._CHANGE_BUDGET` 收口原按 `abs(delta)` 排序，
  跨量纲不可比（翼片 5 档 vs 束角满幅 0.05），改为 `|delta| / max_delta`。
- **验证**：pytest 2154 passed / 0 failed（云端 CI 与 Full CI 双绿）；
  便携包 80 项深度自检全过（`model_type=nn`）。
- **口径清理**：全仓「N 项参数」的说法统一回 20（`api/routes.py` /
  `engine/*` / `report/builder.py` / `db/store.py` 等 30 余处仍是 21）；
  便携自检项数按脚本实际值（80）表述；`scripts/audit_verify_probe.py` 的
  文档串检查从「写死文件名 + 写死数字」改成扫全包比对，避免只能认出昨天的错。

### v1.6.12：调教性能模型覆盖 24/24 赛道（2026-11-02）
- **覆盖补全**：遥测锚定 19 站 + 几何推定 5 站（jeddah / las_vegas / lusail /
  sao_paulo / yas_marina）。几何推定用 19 站拟合的全局常数（每弯类等效弯长 /
  制动占比 / 圈速 = c0 + c1·长度/1000 + c2·Σ(1/v)）套 `domain.track` 的赛道几何，
  拟合中位相对误差 > 8% 直接放弃；逐站来源写进模型 `anchor_sources`，
  报告的 `holistic.simulation.anchor` 与 UI 标签如实标 `authored`（不把推定当实测）。
- **差分校准**：`predict_delta_s = raw(候选) − raw(默认)`，消除每赛道常数偏置
  （`zero_bias` 67.2ms → 0.0ms），默认点恒为 0、任意两套调教的差值不变。
- **结构**：`[32,16]` → `[48,32]`，容纳 24 站响应（19 站时 32x16 的成对排序
  0.785，扩到 24 站掉到 0.748）。
- **新增使用流程评测** `scripts/eval_usage_flow.py`：直接走
  `engine.generate_suggestion`（与 `POST /api/v1/suggest` 同路径），24 赛道 ×
  5 个真实反馈场景，量生效率 / 采纳率 / 收益 / 越界 / 无输入改车，并作为
  第二道发布门禁（不过则模型回滚、报告进 `eval_rejected/`）。
- **已知取舍**：几何推定赛道的标签量级与遥测锚定赛道不同尺度，共享隐层要折中，
  决策相关误差 `fresh_local_mae` 44.46 → 72.55。下一步解法是按赛道标准化标签。

## 2026-09 优化迭代

### 数据只在安装文件夹内 + 安装即完整（2026-09-20）
- **用户诉求**：「所有数据只能在安装文件夹中，github 上下载安装的就是训练好后
  完整无误的 F1OPT 系统，和本地一样」。
- **数据落点改为安装文件夹（不再跟随 cwd）**：
  - 新增 `config.install_root()` / `config.default_data_dir()`；
    `Config.resolved_data_dir()` 在未显式配置时返回 **`<安装根>/data`**。
    安装根 = 含 `setup_tuner/` 包的那一层：便携包/仓库开发 = 仓库根，
    `pip install` = 虚拟环境的 `Lib/site-packages/`。
  - 影响面全部改到 `resolved_data_dir()`：`app.py`（Store / 启动清理 / 关闭清理 /
    启动日志）、`api/routes.py`（录制列表与导出）—— 从任意 cwd 启动，
    录制 / 数据库 / 派生数据都落在安装文件夹内。
  - `F1OPT_DATA_DIR` 仍可显式覆盖（高级用法）；默认无需任何配置。
  - 安装目录不可写时（系统级 Python 的 site-packages）给出可操作报错
    （建议用虚拟环境安装，或显式设 `F1OPT_DATA_DIR`），而不是抛裸 OSError。
- **安装即完整（可验证）**：新增 `tests/test_install_layout.py`（12 条）锁定：
  - 数据目录 = `<安装根>/data` 且**换 cwd 不变**（`tmp_path` / 深层目录 / 家目录）；
  - 包内必须含：两个训练好的模型（并**实际加载**：`available=True`、覆盖 ≥13 赛道）、
    UI（index.html / app.js / style.css）、**≥24 个赛道 SVG**、SQLite schema、
    24 条赛道数据（含 madrid / suzuka / monaco / spa / monza）；
  - **脱离仓库根**（cwd 换到空目录）仍能解析到包内模型，且
    `model_type="nn"` —— 安装形态下不会静默降级。
- **实测（空 venv，无关 cwd）**：`pip install <repo>` → 从 `D:/foreign_cwd` 启动 →
  数据落在 `Lib/site-packages/data/`；`/suggest{hybrid}` =
  `model_type=nn / nn_available=true / gain 449 ms / 含悬挂刚度改动`；
  工作目录未被写入任何数据。
- 更新 README（数据与隐私 / 安装章节 / 配置表）与验收脚本口径。

### 遥测数据关闭即删（录制除外）/ 仓库整理 / README 重写 / 可安装性（2026-09-20）
- **用户诉求**：「遥测数据，除了录制的，其他的关闭后都要删除」「准确同步、整理
  github 项目文件、重新写 github 页面」「确保能从 github 正确安装」。
- **遥测数据清理**（`setup_tuner/telemetry/cleanup.py`）：
  - **保留**：`data/recordings/`（用户录制）、`data/f1opt.db`（反馈/建议历史）、
    模型产物；**删除**：`data/training/`、`data/sim_telemetry/`、`training_dataset.json`。
  - 安全护栏：**白名单**（绝不递归删 data_dir 本身）、路径含 `recordings` 一律跳过、
    拒绝在文件系统根 / 用户主目录 / 桌面执行、失败不致命、支持 `dry_run`。
  - **启动时 + 关闭时各清一次**：关闭钩子只覆盖优雅退出，进程被强杀/崩溃时
    不会触发 —— 实测确认过这一点，故在 lifespan 启动阶段补一刀（幂等）。
  - 开关：`f1opt --keep-telemetry` / `F1OPT_KEEP_TELEMETRY=1` 可保留派生数据。
  - 测试 `tests/test_cleanup.py`（19 条：该删的删 / **录制一个字节不动**（含嵌套）/
    dry-run / 危险目录拒绝 / 幂等 / 启动清理 / keep 开关）。
- **可安装性（从 GitHub 装完就能用）**：
  - 模型产物从仓库根 `data/models/` 移到**包内** `setup_tuner/resources/models/`
    并加入 `package-data` —— 此前 `pip install` 后仓库根不存在，模型找不到 →
    静默降级为纯规则（"装好了却没用上模型"）。新增 `engine/model_io.py` 统一解析
    顺序：显式 → 工作目录 `data/models/` → 仓库根 → **包内资源**。
  - `pyproject.toml` 打包 `setup_tuner.resources`。
  - **实测**：新建空 venv → `pip install <repo>` → 从任意 cwd 导入 → 模型
    `available=True` 且路径在 site-packages 内；启动 `/suggest{hybrid}` →
    `model_type=nn / nn_available=true / gain 449 ms`，且含刚度类改动。
- **CLI 补全（此前文档与实现不符）**：`main(argv)` 原先忽略全部参数 ——
  `f1opt --help` 会直接启动服务挂住终端，README 里的 `f1opt feedback/search`
  子命令从未存在。现提供真实参数集：`--host / --port / --no-browser /
  --keep-telemetry / --version / -h`（`--help`、`--version` 立刻返回 0）。
- **配置双键查找**：README 一直文档化 `F1OPT_*` 前缀，代码却只读无前缀键
  （按 README 设 `F1OPT_DATA_DIR` 会被静默忽略）→ 现两者都认，带前缀优先。
- **仓库整理**：
  - `data/sim_telemetry/`（24 赛道模拟包流，约 1.4MB）**移出 git**（可随时用
    `scripts/generate_sim_telemetry.py` 重新生成，且与"关闭即删"矛盾）；
  - 删除 3 个被误提交的探针产物（`*_probe_result.json`）并加 gitignore；
  - 删除死脚本 `verify_calibrator.py`（引用已不存在的 `setup_tuner.physics`
    与已删除的 `D:/F1TelemetryCollector`，根本跑不起来）；
  - gitignore 补 `data/training/`、`data/training_dataset.json`、探针产物。
- **README 重写**（GitHub 落地页）：修正全部与代码不符的内容 ——
  删除虚构的 `feedback/search` 子命令、虚构的 `F1OPT_LLM_*` 与"内置小模型"、
  过期的 v1.3.1/f1opt.exe 下载链接（实际最新为 **v1.5.8 / F1OPT-portable.zip**）、
  错的目录树（`f1opt/` → `setup_tuner/`）；补真实的安装方式、参数、数据策略、
  实测指标与文档索引。
- **附带修复**：包文档串（"零 ML/零 LLM"、"F1 25"）更新为 2026 与神经网络模拟
  优化的真实口径；`verify_new_features` / `api_endpoint_test` 同步。
- **验证**：`pytest -q` **2117 passed / 3 skipped**；`ruff` 全绿；`node --check` OK；
  真实进程 E2E：启动 → 残留清理 → `/suggest` → 强杀 → 数据目录仅剩录制与数据库。

### 关联面同步 + 悬挂几何全赛道参与（2026-09-20）
- **用户诉求**："更改过的部分的关联部分也要改"、"调教整体性思维太差了，悬挂几何
  什么的都没有"。
- **悬挂几何缺失的真实根因（已修）**：C 矩阵**每个维度都覆盖**悬挂/几何/防倾杆，
  规则引擎的 delta 也有这些项，但整圈优化器把它们清零后，`holistic_coherence`
  的「机械抓地参与度」恢复规则只在 `traction_index >= 0.35` 的赛道触发 ——
  suzuka 0.22 / spa 0.26 / hungaroring 0.29 / silverstone 0.17 全部漏掉
  （实测 36 个赛道×症状组合里 **10 个完全没有机械项**）。
  - 门槛 0.35 → **0.10**（13 条赛道最低 0.10，全部触发）；
  - 需求信号从「抓地/牵引」扩到「抓地 / 牵引 / 入弯响应 / 高速稳定 / 重刹稳定」
    （这些维度在 C 矩阵里同样由机械项承担）。
  - 修复后 8 赛道 × 5 症状 = **40/40 场景均含悬挂几何改动**。
  - 回归测试 `tests/test_holistic.py::TestMechanicalParticipationAllTracks`
    （全赛道有机械项 + 置换而非追加）；**负向验证**：门槛还原 0.35 → 2 用例变红。
- **关联面同步（同一轮改动涉及的其它位置全部跟上）**：
  - **UI**：模型下拉去掉重复档（原"神经网络模拟 / 纯规则 / 神经网络模拟"三项里两项
    同义），改为「神经网络模拟优化 / 纯规则（快速）」；顶栏不再直接打印
    `HYBRID`/`NN` 这类内部值，改用可读标签（`modeLabel`）；**报告新增"神经网络模拟"
    面板**（模型描述 / 迭代轮数 / 采纳次数 / 模拟圈速提升 / 逐步采纳轨迹）——
    模型是否真的在跑，用户直接看得见；配套 `.holistic-sim` 样式。
  - **报告透传**：`report/builder.py` 补 `nn_available` / `requested_model_type`
    （此前 API 返回值里看不到模型是否生效）。
  - **API 描述**：`SuggestRequest.model_type` 说明改为新语义（nn/hybrid 等价，
    降级必给 reason）。
  - **检查脚本**：`scripts/api_endpoint_test.py` 第 8 节从"三档都返回 200 即通过"
    升级为**语义校验**（rule→`nn_available=false`；nn→真跑且迭代为正；
    hybrid 与 nn 逐位一致；降级必须有 reason）—— 旧写法正是"请求 nn 却静默降级"
    这一真实缺陷能长期存活的原因；`verify_new_features.py` 同步。
  - **重训流水线**：`scripts/retrain_all.py` 从 3 步扩到 **5 步**（补
    `build_setup_sim_dataset` + `train_setup_sim_nn`），并支持 `--skip-sim-nn`；
    否则"重训"不会更新真正驱动调教优化的那个模型。
  - **文档**：`docs/Telemetry_Trained_Setup_Model.md` 顶部加架构更新指引
    （该文描述弯速代理；调教优化的模型驱动环节见新文档）。
- **验证**：`pytest -q` **2094 passed / 3 skipped**；`ruff` 全绿；`node --check` OK；
  `api_endpoint_test.py` **24 passed / 0 failed**；本地实测 `/suggest{hybrid}` →
  `model_type=nn / nn_available=true / simulation{iterations:3, accepted:7,
  gain_ms:226}`，且 delta 含 `front_anti_roll_bar -1 / rear_anti_roll_bar +1`。

### 大改：调教优化真正用上「遥测锚定训练 + 神经网络模拟优化」（零 PyTorch）(2026-09-19)
- **用户诉求**（原话）："调教优化还是不能用模型，什么 pytorch 未安装什么的"、
  "只能是参数矩阵给神经网络模型方向，由神经网络不断模拟优化"、
  "根本就没有利用遥测数据训练模型并应用于调教优化"。
- **根因（三条全部为真）**：
  1. 旧神经网络分支依赖 **PyTorch**（venv 里没装）+ 权重文件 `data/nn_weights.pt`
     不存在 → `NNModelManager.available` 恒为 `False`，`nn`/`hybrid` **静默降级**
     为纯规则引擎；UI 明确提示"缺 PyTorch/权重"。
  2. 旧训练脚本用**规则引擎自己生成标签**（"因为暂时没有真实 F1 数据"）——
     学到的只是规则引擎的复制品，没有遥测参与。
  3. 旧实现是"规则 60% + 网络 40%"的一次性加权，**没有"不断模拟优化"** 这个环节。
- **大改方案（三段式，全部落地）**：
  1. **数据**：`scripts/build_setup_sim_dataset.py` —— 以 **80k+ 真实 2026 逐弯遥测**
     （TracingInsights）为锚点（每赛道每弯的入弯/弯心/出弯速度、弯时、刹车占比、
     赛道中位圈速、直道占比），叠加**文档化的准稳态车辆动力学**（v ∝ √抓地、
     诱导阻力 ∝ 下压力² 产生内点最优、轮胎工作窗口/刹车平衡双侧罚、离地过低刮底罚），
     生成 18200 条「调教 → 圈速增量」样本。
     方向校验：逐赛道最优翼角排序 monaco +12 / hungaroring +11 … monza −1 / spa −6，
     与 F1 调教共识（Monaco 最高下压力、Monza/Spa 低阻）一致。
  2. **模型**：`scripts/train_setup_sim_nn.py` —— **纯标准库 MLP**（`pure_nn`，
     零第三方依赖）拟合上述数据，输出缩放标定；验证集 **MAE 53.3 ms / R² 0.9959**
     （零改动基线 2758 ms）。模型落盘 `data/models/setup_sim_nn.json`。
     关键指标：**相邻候选差异的方向正确率 90%（>30ms 的显著移动 95%）**，
     接受阈值据此定为 20ms。
  3. **管线**：`setup_tuner/engine/setup_sim.py`（模型加载/特征/推理，纯标准库）
     + `setup_tuner/engine/sim_optimizer.py`（**坐标上升的模拟精修**）+
     `engine.generate_suggestion` 接线：
        参数矩阵给方向（Dx×C → 圈级优化 → 收口 = delta0）
          → 神经网络不断模拟优化（逐参数试步 → NN 预测圈速 → 保留更优）
          → 报告 `holistic.simulation`（模型描述 / 迭代轮数 / 采纳次数 / 轨迹 / 提升）
- **整体性守门（防止模拟优化把车手需求当空气）**：接受候选需**同时**满足
  `模拟提升 ≥ max(20ms, 5.0 × 目标代价增量)` 且整轮代价预算 ≤ 0.08（"付得起"原则）。
- **降级契约**：模型不可用 / 赛道不在覆盖范围 / 无诊断输入（无症状且无遥测发现）
  → **逐位原样返回**，行为与纯规则路径一致（合成 id 的既有测试不受影响）。
- **删除**：`engine/nn_model.py`（torch 分支）、`scripts/train_nn_model.py`（规则自模仿训练）；
  UI 文案与提示同步更新（不再有"缺 PyTorch"）。
- **修复的附带缺陷**：`LapAggregator` 新增**逐弯通过时间**（Packet 2 的
  `m_lapDistance` 定位 + `m_currentLapTimeInMS` 做时钟 → `snapshot["corner_times_s"]`），
  取代 `/suggest` 里此前那段**错误实现**（把"当前累计圈速"当成弯时，且对未覆盖赛道
  会抛 AttributeError）；遥测代理模型的"车手未反馈问题自动发现"由此才真正可用。
- **验证（用户要求的"利用现有遥测验证优化性能"）**：
  `scripts/verify_optimization_telemetry.py` 对 6 赛道 × 3 场景跑端到端，输出
  NN 判决 + **解析仿真器（训练标签真值源）独立复核** 双列结果 + 赛道签名：
  NN 判定平均提升 **+367 ms**，真值复核平均 **+631 ms**（NN 保守、无自我套利），
  18/18 场景均有提升；报告落盘 `docs/Optimization_Verification.md`。
- **本地实测**：`uvicorn setup_tuner.app:create_app` + `POST /tracks/current` →
  `/feedback` → `/suggest {model_type: hybrid}` 全链路 200；
  报告返回 `model_type="nn" / nn_available=true / simulation{iterations:3, accepted:3,
  gain_ms:295.02}`。**不再需要 PyTorch。**
- **测试**：新增 `tests/test_setup_sim.py`（28 条：归一化/特征/加载降级/推理/缩放/
  引擎契约/边界与胎压对称/确定性）+ 回填 `tests/test_lap_aggregator.py`
  （逐弯计时 4 条）；`pytest -q` **2092 passed / 3 skipped**；`ruff` 全绿。

### 反馈生命周期：生成后"消费"（跨圈不串味）+ 假绿/失效检查修正 (2026-09-19)
- **用户诉求**："前一圈的车手反馈在点击生成优化后调教要清除，要不然杂着后一圈吗"。
  根因：`/suggest` 读**累积**反馈，跨圈时第 2 次生成同时受第 1 圈 F1 + 第 2 圈 F2
  影响，而 F1 针对的问题已被上一轮调教修正 —— 混入即噪声。
- **修复**：`POST /api/v1/suggest` 新增 `clear_feedback_after_suggest`（默认 `True`）：
  生成**成功后**清除本赛道反馈并如实返回"已清除 N 条"。时序为**落库成功之后、
  WS 推送之前**（前端收到 WS 事件即刷新不会读回旧数据）；生成/落库失败时保留
  反馈供重试；清除失败非致命（建议已落库，记日志不 500）。设 `False` 保留累积
  语义（连续重新生成 / 性能基准等）。`Store.clear_track_feedback` 返回删除条数，
  空赛道返回 0（幂等）。
- **前端**（`ui/app.js`）：生成成功与 WS 事件后自动刷新反馈摘要与赛道图"已反馈"
  标记；`loadExistingFeedback` 改为**先重置旧标记再重标**（原实现只累加，清除后
  赛道图残留已反馈圆点）。
- **假绿测试修正**：`test_increasing_strength_increases_delta_magnitude` 原用
  `strength=5`（合法区间 [1,3]，HTTP 422 被静默忽略）—— "强度更大"比较的是同一份
  输入。现改合法上限 3、同一弯道，并**断言每次 POST 状态码**，杜绝静默失败。
- **失效检查修正**：`api_endpoint_test.py` 3 处过时断言（21 项参数 → 实际 20 项）
  与非法 `strength: 4`；`run_local_test.py` 同类 `strength: 4`；`perf_benchmark.py` /
  `perf_analysis.py` 连续生成基准须显式关闭清除（否则第 2 次起测到 400 错误路径）。
  修正后端点全检 **23 passed / 0 failed**。
- **验证**：新增 `tests/test_feedback_lifecycle.py` 7 条（默认清除 / 关闭保留 /
  **跨圈纯净性**：两轮结果 == 全新环境仅含第二轮反馈，逐位一致 / 分赛道隔离 /
  store 幂等）；负向验证两轮（停掉清除、还原"读前清除"旧 bug → 3 用例变红）。
  `pytest -q` **2110 passed**；`ruff` 全绿。

### 代理模型推理路径三重去冗 + 测试鲁棒性与遥感可观测 (Iter-300, Opt-007..014)
- **Opt-007..010 全量 CI 工程化**: full-ci 矩阵化 10 组并行；root 组拆 8 步定位云端报错；
  workflow_dispatch 支持 `groups` 白名单定点重跑；每组 JUnit XML artifact（绕开
  GitHub 日志 ~132KB 截断）——首次将云日志不可见失败转为精确定位（1 步→失败用例）。
- **Opt-011 stress 洪泛云适配**: `test_listener_1000_packets_per_sec` 在 Ubuntu CI
  慢调度下同步洪泛会打满 1024 深缓冲丢旧（received=912/3000），属调度特征非代码回归；
  改 50 包脉冲 + 5ms 间隔 + 动态排空（≤5s 轮询稳定即退），语义/总量/90% 阈值不变，
  与 Iter-298 flood-6000 loopback 适配同策。全量云十组首次全绿 (run 34027633752)。
- **Opt-012 predict 单次计算**: `SurrogateModel.predict` 原 build_input_vector 内部
  多算一遍 setup.to_vector()+driver 归一化（driver_corr 又各来一次）；抽出
  `_predict_impl` 返回 (result, x, sec_prior)，sv/dv/tv 每调用只算一次。
- **Opt-013 confidence 零重算**: 单模型 `predict_with_confidence` 原 predict + 
  build_input_vector + sector_priors 三重构建 → 复用 impl 结果；集成模型原
  predict(seed) + 成员逐个 predict_lap_time 求分歧再跑一遍全部前向 → 抽出
  `_predict_members_impl` 供 predict/confidence 共享，成员前向次数减半。
- **Opt-014 predict_batch 批内复用**: 按 track_id 缓存上下文向量，且各项 sv/dv
  单次计算直接拼输入（不再经 build_input_vector 二次构建）。
- **实测（未训练零头路径，300 次）**: predict 1.478→0.579ms (-61%)，
  predict_with_confidence 1.131→0.519ms (-54%)，集成×3 predict 4.41→1.73ms (-61%)，
  集成 confidence 5.11→1.74ms (-66%)。DE 搜索（每次 5k-20k 次预测）实测同源加速。
- 语义零变更（输出数值不变，纯调度去重）；tests/model/test_surrogate.py 23 过、
  test_optimizer+test_diagnostics 44 过，云端全量推后复核。

### 预测链路全击向量化与零件共享 (Iter-301, Opt-016..019)
- **Opt-016**: `_driver_sector_correction` 16+4 项 Python 逐项循环 → numpy 预设数组
  (`_CROSS_DI/SI/SEC/GAIN/KEYS` + track_type 预展开 amp 向量 + bincount/matmul);
  fuzz 4000 例 |Δ|max=4.5e-8; 11.1→7.9µs/call.
- **Opt-017**: `setup_penalty_s` 22 次 (getattr + `SETUP_FIELDS[name].step` + scale dict)
  → `{track_type: coef向量}`模块常量 + 逐赛道最优向量缓存 + `np.dot`. fuzz 3000 例
  |Δ|max=2.7e-15; 7.3→6.0µs/call.
- **Opt-018**: 集成模型出入共预——`_predict_parts` 把 (x, 双种先验, driver 修正)
  抽为与成员解耦的纯函数, `EnsembleSurrogateModel` 各成员只跑 `_predict_from_parts`
  的 torch 前向（原实现每个成员重复构建全套物理/输入向量）。
- **累计效果 (R3+R4, 基准同环境)**: predict 1.478→0.474ms (-68%);
  predict_with_confidence 1.131→0.435 (-62%); 集成×3 predict 4.41→1.25 (-72%);
  集成 confidence 5.11→1.33 (-74%). DE 搜索 (5k-20k 次预测/次) 直接受益.
- 语义不变式: 数值近位一致 (fuzz max diff ≤ 5e-8), 测试集 model 组 1713 过作代理回归.

### 推理批组装向量化与不变件缓存 (Iter-302, Opt-020..022)
- **Opt-020**: `SurrogateModel.predict_batch` 的微汇编重写: (N,23) setup 矩阵回应
  `_setups_to_matrix`, (N,41) 一次 `concatenate` —— 取代逐项 to_vector+concatenate;
  **15.46 → 7.72 ms (-50%)** ≅ DE 35 代预期从 0.54s 降到 0.27s.
- **Opt-021**: driver_corr 中性快轨 — `driver=None`（或矢量恰好全 0.5）时数学上恒 0
  (所有项含 `(dv-0.5)` 全零因子), 直接返回零向量; 跳过赛道解析 + 全部运算.
- **Opt-022**: `track_prior`/`sector_priors` 的不变件缓存 (`_lap_base` 每赛道 1 次
  resolve+benchmark, `_sector_times_parts` 每赛道 1 次 sector_times 读取), 语义不变.
- 等价性证据: fuzz 700 例 (unknown 赛道 + None/mix driver) 批 vs 单条 **逐位一致 0.0**;
  model 组 1713 过为回归代理.

### 集成批量推理零件共享 (Iter-303, Opt-023)
- **背景**: `EnsembleSurrogateModel.predict_batch` 原实现让每个成员对各 item
  重复全链路 (41维输入拼装/两项先验/driver 修正), 谢块数是重复的纯浪费.
- **改动**: 抽 `_predict_batch_parts` 模块级工厂（xu哼零件 (N,41) + (N,3)+(N,7)
  先验矩阵 + (N,3) 修正偏置）; 各成员仅运行 `_predict_batch_from_parts` 的 torch
  前向（原每个成员重复构建全链路）.
- **数字**: ens3.predict_batch N=200: 28.41 → 20.61 ms (-27.4%).
- 语义无变式: 单模型 vs 集成全零头 no-op 路径 beat-for-beat 逐位一致；
  model 组全量回归 1713 过 (本局部代理云).

### xdist 并参后 model 组的修复 (Iter-312, Opt-036b)
- run 34096535967 调查结论：
  * `test_sensitivity_nonnegative` 依赖 test_train 留下的 trained default model 状态
    — 修为此测试自训练 (`train(200, 400, seed=42)`) + monkeypatch `_get_default_model`.
  * 超过 240s timeout 的则源自 xdist 时云 CPU 资源竞争, 而非代码:
    solution = model 组串行 （其余 9 组保留 -n 4).

### 从 landmark 到 numpy 对 (Iter-315, Opt-039)
- SurrogateModel/Ensemble.predict_batch_from_vecs 提供 `raw=True`, 直接拿 
  `(laps (N,), responses (N, 7))` 步矩阵 — 整瓣 DE 里轮 ~100ms; 
  `objective_vec` 用 raw 计算 proxy_arr, 整批写入 cache.
- 搜索繁度 326→307ms, 不可儿化 battle/bench 闭法可 Map.

### DE cache 键的代码成本归一 (Iter-314, Opt-038)
- `search_setup` 键看板从 `tuple(np.round(vec, 6))` 改为 `np.round(vec, 6).tobytes()` —
  每代 DE 缓存 lookup 的 round 调用从 ~19.4k → 1 (-63% 串行开销 total); 搜索 558→326ms.

### 深 kernel 合并 Opt-037 (Iter-313)
- 强化学习运动堆栈: DE 内环不再 CarSetup 重构. 创业及其从 `snapped` 归一化矩阵
  直接以 `predict_batch_from_vecs` 喂给 surrogate / 集成, 跳过 `model_construct`,
  `_setups_to_matrix` 与 `from_vectors_fast` 构造 — 路线移除 4,139 次 pydantic 模型次调用.
- `setup_penalties_from_full_mat`: 惩罚也从 norm 矩阵直接算 (再不从 CarSetup dict).
  约束 ``_constraint_penalty_vec`` 把前后 ride/camber/胎压判定推向 numpy.
  fuzzy 2000 行列 max|Δ| = 0 (lap / sector / response 均一致).
- 结果: `search_setup(100 iter)` 889→558ms (-37%), profile 函数调用数 826k→309k.

### 云端活运工器注入 (Iter-311, Opt-036)
- **Opt-036**: full-ci 每组 `-n 4` pytest-xdist 并行, 本地以 1716 模型组验证:
  381s → 245s (-36%), api/feedback/driver 组同步缩短.
  runner 资源鸡 3-4 核, xdist 合理周边共享 CPU 会收获大部署.
- 修复: 本局部 sandbox 多进程 spawn 4 个测试群 (TestWindowsCompatibility) 失败
  为已知环境边界 — Ubuntu 云 runner 不受影响.

### 集成完整性损失补复 (Iter-310, Opt-034/035)
- **Opt-035 (fix)**: `surrogate.py` 尾段（ensemble predict_batch 后半 + save/load/
  state_dict）在多次渠道切换中丢失 → 全量补齐 + 新增 3 条回归测试.
- **Opt-034**: `predict_batch` 输出装配向量化 — np.maximum 替代逐行 max(0.01),
  `sec_clamped.sum(axis=1)` 替代逐 python sum; N=330 時 5.2 → 4.7ms (-10%).
  浮点语义差异 ≤ 6.7e-10 （实测）.
- 测试加固： test_surrogate +3 （集成批形状， 集成-单成员等价， 集成 save/load 复环）.

### 训练数据生成剔除校验器开销 (Iter-309, Opt-033)
- **Opt-033**: train.py 的 6 处数据生成 (`_random_setup` / `_realistic_setup_from_plan`
  / `_realistic_random_setup` / `_perturb_setup` / feature_importance 测试）从
  `CarSetup.from_vector` （每样本 23-字段 pydantic 验证器) 换为
  `CarSetup.from_vector_fast` (model_construct 零验证）. 对训练集 8k 样本减少
  23 × 8k = 184k 次 from_vector 验证, 生成时间降 27% (500样本： 96.9 → 70.4ms).
- 规约: 所有输入已 [0,1]-取样 (LHS/perturb clip 保证), 绕验证器 ≠ 引入风险
  (fuzz 2000 例 from_vector vs fast 完全一致).

### 云栅栏解锁 + 全量云验证恢复 (Iter-308, Opt-032)
- **Opt-032 (infra)**: 用户完成 GitHub 邮箱验证, 足止反滥用栅栏踢除:
  - `git push` 恢复 (Everything up-to-date 正常握手);
  - `workflow_dispatch` 足出 run → `queued` → 全 10 组并行运行, 8.7 分钟完成;
  - 验证: run 34087044389 — api/driver/observability/e2e/data/telemetry/feedback/model/ui/root 全 success.
  - 结论: 前几轮 fuzz-优化在真实云端 3376 测试中全合格式 (Opt-001..030 全净过).
- **增量**: push 切换回 su git push (Contents API 回退路径保留于台账).

### DE 内环批构造 + 源代码结构清理 (Iter-306, Opt-030)
- **Opt-030**: `CarSetup.from_vectors_fast` 一次构造 N 行 (mat (N,23) np 运算),
  objective_vec 的 cache-miss 行不需要零循环地 model_construct-单份.
  micro 基准 200 行: 5.73 → 2.30 ms (-60%); DE 全搜索内累积呼出数再降.
- 取向: 某路径「逐创建」改为「数据驱动批生成」, 与所有其他批优化 (20/24/27) 一致.

### DE 搜索熵挤压 + 仓库卫生 (Iter-305, Opt-026..029)
- **Opt-026**: 推理句子 `no_grad` → `inference_mode` x 6 (surrogate / diagnostics /
  feature_importance) — 语义更适合只推理的环境; 数值/行为音同.
- **Opt-027**: `CarSetup.from_vector_fast` —— model_construct 绕过 model_validator
  (23 x _check_value); DE 批量 objective_vec 每行从 always-construct 改为 cache-miss
  时才构造. search_setup(100) 1031.6 → 473.5ms (-54%); 总函数调用 436万 → 123万.
- **Opt-028**: `_step_decimals` 按 step 缓存 (log10 从 19671 次 → 一次);
  配套内部去重. search_setup(100) 473.5 → 460.6ms.
- **Opt-029**: 仓库清理 — 删除 半成品/R10_迭代训练/ (11 个历史迭代的 add-hoc
  patch/log/zip 工件, 开发脉络以 docs/OPTIMIZATION_100.md + 压箱记录为准).
- fuzz 行为等价: `from_vector` vs `_fast` 2000 随机向完全一致;
  search_setup 结果 (10/35/100 iter) 保持原数值 (seed 静态断言).

### 批预测“乘法双线” —— 逐条数字缝纫剔除 (Iter-304, Opt-024)
- **Opt-024**: `predict_batch` 的 prior 路线从逐项循环改为全批向量化, 新增
  `setup_penalties_batch` bridge API （按 canonical track 分组的 numpy dot, 与
  单函数同分子分母/bit 级一致）+ `_lap_base`/`_sector_times_parts` 不变件缓存
  复用; response 先验的「avg_speed/task_type双决定于性 + 常量尾」一并常量化.
  **N=330 批量从 7.72 → 5.22 ms (-32%)** (R5 累计 15.46 → 5.22, -66%);
  ensemble batch 小降 (20.61 → 19.09ms, -7%).
- 结构清整 (Opt-025): `_predict_parts` 唯一供 predict/confidence/_batch_parts/ensemble
  四方复用，消除批斗(各种拷贝变体)的分散重复.
- 言义等价（fuzz 800 例混合 driver/赛道/未知道批 vs 单条 max|Δ| = 0.0）——
  数字路径完全一致，不改任何输出.

### 百项深度优化计划启动：全量云端 CI + 遥测解析热路径消冗 (Iter-299, Opt-001..006)
- **Opt-001 全量云端 CI**: 新增 `.github/workflows/full-ci.yml` — push 到 main 或
  手动 workflow_dispatch 即跑完整 `tests/` 套件（pytest-timeout 300s/用例，作业上限 45min）。
  此前 ci.yml 只跑 5 个快测文件、全量验证仅靠本地；本项起每次推送都经云端全量回归背书。
- **Opt-002**: `.gitignore` 补 `.deps/`（本地免 pip 引导的依赖目录，防污染仓库）。
- **Opt-003..005 遥测解析热路径消冗**: `parse_car_telemetry` / `parse_final_classification` /
  `parse_car_damage` 三处「每包 dummy unpack 数字段」消除 —— 模块级预计算
  `_TELEM_FPC`/`_FC_FPC`/`_DMG_FPC`，每包省 1 次 `calcsize` + 1 次全量 dummy unpack
  （packet id 6 为 60Hz 最高频遥测包）。
- **Opt-006**: `parse_motion` 的 `g_force_idx` 提升为模块常量 `_MOTION_GFORCE_IDX`，
  消除每包列表推导。
- 语义零变更：仅提升不变式，不改任何解析输出；全量 `tests/` 套件本地 + 云端双重验证。
- 跟踪文档：`docs/OPTIMIZATION_100.md`（10 切片 × 10 项 = 100 项总台账）。

### 真实 F1 26 遥测数据验证 + ERS 口径定案 (Iter-298, R4)
- **真实数据最终裁判**: 使用用户实测 112,036 帧 F1 26 遥测数据包 (14 包类型) 全量逐包验证,
  解析 0 失败, 头部字段 20,000 帧 0 不匹配; 新增抽样脚本 + 抽样集 fixture 回归测试
  (`tests/telemetry`, commit 06cb44d / 3c41ed1)。
- **ERS 电池容量定案 = 4MJ (非 9MJ)**: 真实数据 `m_ersStoreEnergy` n=386,232 全部 ≤4,000,000J,
  p50=p90=p99=max=4MJ; 与 Go 权威源 `MaxERSStoreEnergyJoules = 4_000_000` 一致。
  单圈收割上限 ≈7MJ (`m_ersHarvestLimitPerLap` 92.7% 为 7.0); 单圈部署上限 9MJ 保持。
  语义: 4MJ 电池 + 圈内收割-再部署循环 → 单圈总部署可达 9MJ (9 ≤ 4+7 自洽)。
  R3-I (98b5b7a) 容量 4→9 属过度修正, 本轮纠正回 4 (commit 5326dd9)。
- **口径补丁**: optimizer `p_search --iterations` 默认 100→200 与 holistic 收敛一致;
  `energy_budget.plan()` 内 `recovery_per_lap = min(recovery, 7.0)` 防超收;
  6 处 ERS 注释/docstring 同步为 4/7/9 口径; 测试断言 ≤9.0→≤7.0,
  `test_iter164` tolerance 1e-6→1e-3 吸收 scipy-DE 数值噪声 (commit 97b76b4)。
- **trackId=0 = 墨尔本 Albert Park (5276m)** 定案 (初判巴林系误判, 经 4号 R4-B 质疑 +
  1号 独立复核纠正; 解析器正确无缺陷)。
- **stress 测试 loopback 适配**: `test_stress_udp_flood_6000_motion` 突发参数
  (chunk50/sleep2ms) 在 Windows loopback 上触发内核丢包 (确定性 56%), 非代码回归
  (裸 UDP echo 同模式同样丢包; 真实 60Hz 节拍 600 帧零丢失);
  改为单包逐发 + 0.3ms (6000 帧总量与 ≥75% 断言不变), 连跑 3/3 全绿。
- **发布 v1.2.1**: 基于上述修复重打包 `dist/f1opt.exe` (211.4 MiB,
  SHA256 `09A7989E...317D9DD`)，创建 GitHub Release v1.2.1 并上传 exe 资产，
  README 下载区同步为最新版直链 + 校验哈希（6 提交 06cb44d..775b7d6 SSH push main）。

## 2026-08 优化迭代

### 遥测 g-force 缩放统一 + active_aero 编码统一 (Iter-297)
- **Motion g-force 修正**: F1 26 g-force 为 int16 量化 (÷1000)，此前 `parse_motion`
  原样透传使统一帧 `g_lat` 为 2500 量级；现 `parse_motion` ÷1000 转为 G 单位浮点，
  `aligner` 同步改为线性插值（不再入 `_INT_KEYS`），与全库消费者
  (quality_score/analytics/surrogate) 口径一致。
- **active_aero 编码统一**: 遥测 helper 统一为 0=Z/1=X（`is_high_downforce_mode(0)` 修正）；
  setup 三态(0=Z/1=Balanced/2=X)保留并加注释去歧义（见 `setup_schema.py`）。

### 多轮对话指代解析接线 (Iter-296)
- 修复「准确理解车手反馈」多轮场景缺陷: `resolve_reference` 此前只替换
  「这个/那个/这/那」, 不含「它」; 且该解析结果从未在 feedback 引擎 run 流程接线,
  导致第二轮「它还会推吗」被 `_classify_driver_intent` 判为 other 而非 understeer。
- 修复: `conversation.resolve_reference` 增加「它」指代; `engine.py` 的 run/run_async/
  run_stream/run_stream_async 四入口在分类 driver_intent 前先做指代解析。
- 端到端验证: turn1「T1 入弯总推头」→ understeer; turn2「它还会推吗」→ 解析为
  「推头还会推吗」→ understeer (此前为 other)。

### 反馈模板分组补全 (Iter-295)
- 修复「最全模板参考」缺陷: `corner_apex_speed`(弯心速度) 与 `corner_kerb_usage`
  (路肩使用) 两个弯道级模板 (Iter-196 新增) 此前未被 `FEEDBACK_TEMPLATE_GROUPS` 引用,
  导致 ``f1opt template --group corner`` 只返回 4 个、``--group all`` 只返回 10 个,
  遗漏这 2 个模板。现 corner 组 6 个、all 组 12 个, 与 `DRIVER_FEEDBACK_TEMPLATES` 一致。
- `/api/templates` 端点复用同一分组, 修复后 corner=6 / all=12 端到端生效。

### 策略面板「Pirelli 选胎」数据补全 (Iter-294)
- 修复前端策略卡片永远显示「—」: `model/strategy.py` `optimal_strategy` 此前未返回
  `pirelli_compounds`, 现新增 `_compound_laps` 从进站列表推导各配方 (软/中/硬) 圈数,
  如 53 圈 → `{soft:17, medium:17, hard:19}`, UI「Pirelli 选胎 (软/中/硬)」卡片正确显示。
- 端到端复核 dashboard 各图表数据源: strategy (plan.stops / tire_wear_projection /
  fuel_projection) / weather (GET, grip/lap/compound/setup) / bayesian (history) /
  pareto (front + 3 anchor setups) 前后端字段契约一致。

### UI 中文化 + 精简搜索参数 (Iter-293)
- 赛道下拉框全部显示中文名 (如「日本大奖赛 · 铃鹿」), 不再显示英文赛道名;
  `f1opt/data/tracks.py` 新增 `TRACK_NAME_CN`/`TRACK_COUNTRY_CN`/`TRACK_TYPE_CN`
  与 `track_name_cn`/`country_name_cn`/`track_type_cn` 辅助函数 (24 条赛道全覆盖)。
- `f1opt/api/app.py` `_track_dict` 注入 `name_cn`/`country_cn`/`track_type_cn` 三个字段;
  index.html 的赛道信息行 (国家/类型) 与 dashboard.html 同步中文化, "Sprint"→"冲刺赛"。
- 移除智能分析中心「调教搜索」里的「随机种子」输入框 (bayes/pareto), 后端 seed 使用
  默认值 42 —— 普通用户无需关心该高级参数。
- 修复 index.html 调教面板漏显 4 项 (active_aero_mode/x_mode_activations/engine_braking/
  ballast): `SETUP_GROUPS`/`SETUP_GAME_GROUPS` 21→23 项, 「当前调教 (23 项)」面板与
  游戏格式导出现完整覆盖全部 23 维调教参数。
- 智能分析中心推荐调教表格改为中文参数名 + 单位 (新增 `SETUP_FIELD_CN` 映射), 不再
  显示英文 field key (front_wing 等)。

### 双击即用 (无参自动启动智能分析中心) (Iter-292)
- 修复「EXE 打不开」: 此前双击 `f1opt.exe` 无参时 `main()` 仅打印 `--help` 后返回 1,
  控制台窗口一闪而过。现改为 **无参启动时自动拉起 API 服务器并打开浏览器**
  (`http://127.0.0.1:8000/dashboard.html`), 实现「点开即用」。
- `f1opt/cli.py` 新增 `_launch_gui()`: 主线程阻塞运行 uvicorn (Ctrl+C 仍可退出),
  守护线程等待端口就绪后 `webbrowser.open` 打开分析中心; 遥测监听 (端口 20777) 自动开启。
- 显式空参 `main([])` 仍保留打印帮助的旧行为, 测试 `test_cli.py`/`test_smoke.py` 不受影响
  (134 passed)。README 补充双击说明。

### 单文件 EXE (one-file) + README 修正 (Iter-291)
- `exe/f1opt.spec` 由 one-folder 切换为 **one-file**: 产物为单个 `dist/f1opt.exe`
  (255MB, 含 torch 训练/推理全栈), 满足「最终是一个 exe」。
- 单 EXE 本地冒烟通过: `--help` / `tracks info monza` (C2/C1/C0) /
  `train --iterations 3` (seg-dnn-torch-v0.3 trained)。
- README 修正: 21→23 维调校、C1-C5→C0-C5、UDP 24 车位、打包产物路径。

### 车手口头反馈识别 + 映射到调教字段 (Iter-290)
- 打通「车手反馈 → 调教分析」链路: `generate_feedback(question=...)` 现调用
  `classify_intent`/`classify_sub_intent` 识别车手口头反馈, 输出 `driver_intent`
  (intent/sub_intent/problem/setup_hint)。
- 问题子意图 (understeer/oversteer/tyre_wear/brake/ers/traction/balance) 映射到
  相关调教字段 (如 oversteer → rear_wing/rear_arb/rear_toe), 供调教分析模型定向优化。
- 补强中文识别: problem_report 增加「甩 / 车尾.*松 / 尾.*松 / 后轴.*松 / 尾部.*滑」;
  oversteer 子意图增加同类信号。此前「车尾太松了, 出弯总是甩」被误判为 other。
- 新增 test_driver_intent_recognized_when_question (含无 question 不附加断言)。

### 模型调校维度 21→23 (engine_braking + ballast) (Iter-289)
- 按 EA F1 2026 权威规范补齐模型优化空间: 新增 `engine_braking` (发动机制动 0-100%)
  与 `ballast` (配重 0-10), 模型 setup 维度 **21→23**, 输入维度 **39→41**。
- 全链路同步: `setup_schema` (字段+5 预设) / `surrogate` (SETUP_DIM/INPUT_DIM) /
  `app` (packet5→CarSetup 映射, 取消 ballast 忽略) / `setup_physics_bridge` (5 optima) /
  `presets` (3 显式 setup) / `causal` (2 条新因果规则)。
- 依据 `docs/F1_2026_Research_Summary.md` 第 17 行: 发动机制动 0-100% (100%=最大能量
  回收 + 入弯过度转向)。
- 测试同步: ~15 测试文件 21/39 → 23/41 断言 + CarSetup 构造补字段。

### 轮胎化合物贯通遥测→UI + rate_monitor 全 17 包 (Iter-288)
- **模块衔接**: `_frame_to_ws` 新增 `actual_tyre_compound`/`tyre_compound`/
  `tyre_compound_name` (服务端用 `tyre_compound_name` 把 uint8 映射为 C0-C6/雨胎),
  实时 UI 新增「轮胎」指示器显示当前配方。此前化合物数据在 aligner 采集后无下游消费。
- **rate_monitor 修复**: 覆盖全部 17 包类型 (复用 `packets.PACKET_NAMES` 单一事实来源),
  旧版本地字典只到 SessionHistory(11), 缺失 TyreSets/MotionEx/TimeTrial/LapPositions/
  CarTelemetry2 → 会误报 `Unknown(12-16)`。
- 训练冒烟测试通过 (seg-dnn-torch-v0.3); API 55 测试 + UI 29 测试通过。

### 权威包大小综合验证 + Event 身体大小 (Iter-287)
- 新增 `TestVerifiedSizes` 参数化测试: 锁定 F1 26 权威规范全部 **17 个包的总大小**
  (Motion 1325 / Session 926 / LapData 1399 / ... / CarTelemetry2 269), 逐一验证
  `validate_packet_size` ok + 解析器在权威身体大小下不崩溃。
- Event (id 3) 身体大小 4→16 (4 字节码 + 12 字节 SpeedTrap 最大 union, 总 45B)。

### 按权威规范重写 Session 数据包 (Iter-286)
- 按 MacManley/f1-26-udp 权威规范重写 PacketSessionData (id 1):
  - 天气样本 20 → **64** (旧版 20 导致 forecastAccuracy 及之后字段错位数百字节);
  - 头字段修正多余 1B (`BbbBHBbBHHBBBBBBB` → `BbbBHBbBHHBBBBBB`);
  - 补 `m_sessionLinkIdentifier` (第 3 个 uint32);
  - 补 `m_DRSAssist` (旧版误名 drivingAssist)、`m_pitStopRejoinPosition` (旧版误名
    RejoinWindow)、`m_gameMode`/`m_ruleSet`/`m_timeOfDay`/`m_sessionLength` 等;
  - 补 **主动空力区** (`m_activeAeroTrackStatus` + Full/Partial 各 8 区) 与 **DRS 区**
    (`m_numDRSZones` + 4 区) — F1 26 主动空力关键数据;
  - 补 weekendStructure[12]、sector2/3LapDistanceStart、startReactionTime 等。
- 身体 614 → 897B (匹配权威规范 926-29); 测试同步 (64 WFS + 16 字段头)。

### F1 26 权威规范: 24 车位 + Motion 速度/g-force + 尾部字段 (Iter-285)
- **关键发现**: MacManley/f1-26-udp 权威规范 (README) 全包数组为 **24 车位** (非 22)。
  所有缓冲区大小 (Motion 1325/LapData 1399/CarStatus 1445/CarTelemetry 1448/
  CarDamage 1133/CarSetups 1233/Participants 1470/FinalClassification 1134/
  LobbyInfo 1062/LapPositions 1231/CarTelemetry2 269) 均与 24 车精确一致。
  标准 2026 赛季为 22 车 (11 队), 但线数组预留 24 车位。
- **NUM_CARS 22 → 24**: 所有 per-car 解析器改读 24 车; `_EXPECTED_BODY_SIZES` 同步。
- **Motion (id 0) 线格式修正**: F1 26 速度由 int16 改为 **float**, g-force 仍为 int16
  (量化 ÷1000); 且 **无玩家额外段** (仅 24 × CarMotionData = 1325B)。
  aligner 将 g_lat/g_long/g_vert 标记为 int16 (最近邻插值 + `_INT_KEYS`)。
- **尾部字段补全**: CarSetups 追加 `m_nextFrontWingValue` (float); LapData 追加
  `m_timeTrialPBCarIdx` + `m_timeTrialRivalCarIdx` (各 uint8)。
- 测试同步 (test_packets/test_robustness/test_aligner 的 22→24 与 g-force int16)。

### 按权威规范修正 Participants + SessionHistory 线格式 (Iter-284)
- 继续用 MacManley/f1-26-udp 权威规范审计, 再修 2 处错位:
  - **Participants (id 4)**：`m_driverId`/`m_networkId`/`m_teamId`/`m_techLevel` 均为
    uint16 (旧版误作 uint8, 导致 `m_name` 起错位), 补 `m_platform`; 60B/participant。
  - **SessionHistory (id 11)**：头为 7 字节 (旧版缺 numTyreStints + 4×bestLapNum 共
    5 字节); LapHistoryData 为 14B (扇区拆 uint16 MSPart + uint8 MinutesPart, 旧版
    误作 11B 且扇区未拆); TyreStintHistoryData 顺序为 endLap→actual→visual (旧版误为
    actual→visual→endLap)。
- 同步 `_EXPECTED_BODY_SIZES` (Participants 1122→1321, SessionHistory 526→1431) 与
  置信度注释 (均升为 HIGH)。新增 Participants/LobbyInfo/FinalClassification 往返测试
  锁定 uint16 字段与字段序 (test_packets)。

### 按权威规范修正 5 个剩余数据包线格式 (Iter-283)
- 继续用 MacManley/f1-26-udp 权威规范审计剩余数据包, 修正 5 处错位/缺失:
  - **FinalClassification (id 8)**：`m_resultReason` 应紧随 `m_resultStatus` (旧版误置于
    tyreStintsEndLaps 末尾, 导致 bestLapTimeInMS/totalRaceTime 起错位 1 字节);
    `m_totalRaceTimeWarnings` 误名 → 改为权威 `m_penaltiesTime`。
  - **LobbyInfo (id 9)**：`m_teamId`/`m_techLevel` 为 uint16 (旧版误作 uint8 且虚构
    `m_networkId`/`m_carTelemetrySetup`), 补齐 `m_platform`/`m_carNumber`/
    `m_yourTelemetry`/`m_showOnlineNames`/`m_readyStatus`; 43 字节/玩家。
  - **TyreSets (id 12)**：20 套 (13 干 + 7 湿, 旧版误作 13 套), 每套 10 字节
    (7×uint8 + `m_lapDeltaTime` int16 + `m_fitted` uint8); 旧版缺 m_fitted 且把
    lapDeltaTime 误作 1 字节。
  - **MotionEx (id 13)**：`m_wheelSlipAngle` 应紧随 `m_wheelSlipRatio` (旧版误置于
    wheelVertForce 之后), 补 `m_frontAeroHeight`/`m_rearAeroHeight`/`m_frontRollAngle`/
    `m_rearRollAngle`/`m_chassisYaw`; 61 float = 244B。
  - **TimeTrial (id 14)**：3 个 TimeTrialDataSet (playerSessionBest/personalBest/rival),
    每个 25B (carIdx + teamId(H) + 4×uint32 + 6×uint8); 旧版只解析首个 dataset 且
    teamId 误作 uint8。
- 同步 `_EXPECTED_BODY_SIZES` (LobbyInfo 925→947, TyreSets 110→202, TimeTrial 72→75)
  与置信度注释 (均升为 HIGH)。测试同步 (test_packets/test_robustness)。

### 修复 CarSetups 线格式 (Iter-282b)
- 按权威规范修正 CarSetups：补 `m_engineBraking`(B)，轮胎压力为 float(4f) 而非
  uint8；旧版把 4 胎压误作 uint8 且缺 engineBraking，导致 ballast/fuelLoad 错位 9 字节。

### 修复 CarDamage 线格式 (Iter-282)
- 按权威规范修正 CarDamage：tyresWear[4](f) + tyresDamage[4](B) + brakesDamage[4](B)
  + tyreBlisters[4](B) + 18 个 uint8 损伤/故障字段 (翼面/地板/扩散器/DRS/ERS/变速箱/
  引擎 + 5 项引擎磨损 + blown/seized)。旧版把 tyresDamage 与翼面损伤误作 float,
  且虚构 suspensionDamage, 导致 tyresDamage 起全部错位。

### 修复 Session 天气预报样本线格式 (Iter-281b)
- WeatherForecastSample 权威规范为 8 字段 (trackTemp + trackTempChange + airTemp +
  airTempChange + rain%), 旧版 `_WFS_FMT` 仅 7 字段 (把两个 change 合并为
  weatherDelta), 导致每个样本错位 1 字节, 20 个样本累计 20 字节错位 →
  forecastAccuracy 及之后字段全部错位。已改为 8 字段。

### 修复 LapData 线格式错位 (Iter-281) — 关键 bug
- 按权威规范核对 LapData: 扇区时间/与前车差距/与领跑差距均拆分为 MSPart(uint16)+
  MinutesPart(uint8), 且位于 lapDistance/totalDistance/safetyCarDelta 之前; 另有
  speedTrapFastestSpeed(f) + speedTrapFastestLap(B)。旧版误作 HH + fff 紧跟扇区后,
  导致 **lapDistance 起全部字段错位 8 字节**, 且缺失 delta 与 speedTrap 字段。
- 修正为 33 字段 / 57 字节每车; `parse_lap_data` 组合 MSPart+MinutesPart 为完整
  `m_sector1/2TimeInMS` + `m_deltaToCarInFront/RaceLeaderInMS` (供 aligner/aggregator)。

### 主动空力消费者迁移到 active_aero_mode (Iter-280)
- 主动空力遥测现来自 Packet 16 的 `m_activeAeroMode` (0=Corner/Z / 1=Straight/X),
  全链路消费者已从遗留 `active_aero_x/z` (无源) 迁移：
  - analytics `active_aero_usage_analysis` 按 mode==1 / mode==0 统计 X/Z 占比;
  - 反馈引擎 `col_multi` + 指标改用 `active_aero_mode`;
  - `_frame_to_ws` / 实时 UI 指示器改用 `active_aero_mode` (1=X-Mode / 0=Z-Mode);
  - 聚合器新增 `_on_car_telemetry_2` (Packet 16), `avg_active_aero_x/z` = X/Z 帧占比
    (分母改用 `car_telemetry2_count`)。
- 测试同步：analytics/feedback/api/aggregator 测试改用 `active_aero_mode`。

### CarTelemetry engineTemperature 线格式修正 + 测试同步 (Iter-279)
- 按权威规范, `m_engineTemperature` 是 uint8 (B), 旧解析器误作 uint16 (H) 导致
  `m_tyresPressure`/`m_surfaceType` 错位 1 字节。修正格式串为 59 字节/车。
- Packet 16 补充 `CONFIDENCE_CARTELEMETRY2` 置信度注释; `PACKET_NAMES` 加入
  CarTelemetryData2。
- 同步更新 6 个测试文件的旧线格式/维度计数/版本号断言 (test_packets/test_smoke/
  test_robustness/test_e2e_scenarios/test_validation_closure/test_smoke_e2e)。

### 修复 CarStatus 线格式错位 (Iter-278) — 关键 bug
- **按 MacManley/f1-26-udp 权威规范**核对 CarStatus 结构, 发现严重错位：
  旧解析器缺失 `m_enginePowerICE` / `m_enginePowerMGUK` / `m_ersHarvestLimitPerLap`
  三个 float, 且虚构了不存在的 `m_activeAeroX` / `m_activeAeroZ` (主动空力实际在
  Packet 16 CarTelemetryData2)。导致 `m_ersStoreEnergy` 起的全部 ERS 字段**错位 8 字节**。
- 修正为 26 字段 / 59 字节每车；新增 `parse_car_telemetry_2` (Packet 16, 主动空力
  `m_activeAeroMode` 0=Corner/Z / 1=Straight/X + 超车可用性)；aligner 改用
  `active_aero_mode` / `active_aero_available`。
- 测试：test_packets CarStatus round-trip 更新为权威 26 字段。

### ERS 模式分析回归测试 (Iter-277)
- 新增 `test_ers_deploy_mode_classifies_hotlap`：验证 mode 2 归类为 Hotlap、
  mode 1 归类为 Medium，锁定 Iter-276 的 ERS 模式映射一致性。

### 修复 ERS 部署模式映射错位 (Iter-276)
- **`deploy_mode_hotlap_pct` 误判 mode 1 为 hotlap**：F1 UDP `m_ersDeployMode` 为
  0=none/1=medium/2=hotlap/3=overtake，反馈引擎原 `deploy_mode==1.0` 把 medium 当成
  hotlap，导致 hotlap 占比统计错误。改为 `==2.0`。
- **UI ERS 模式名错位**：实时面板 `modeNames` 原为 5 项 (无/低/中/Hotlap/超车),
  与 4 种模式不符 (模式整体后移一位)。改为 `["无","中","Hotlap","超车"]`。
- 测试：`test_hotlap_pct_uses_mode_2` (mode1+mode2 各半 → hotlap 50%)。

### 仪表盘策略结果显示 Pirelli 选胎 (Iter-275)
- 分析中心「赛道策略」结果面板新增「Pirelli 选胎 (软/中/硬)」卡片, 渲染
  `/api/strategy/plan` 返回的 `pirelli_compounds` (C0-C5), 与 API/CLI 三端一致。

### CLI 赛道详情附带 Pirelli 选胎 (Iter-274)
- `f1opt tracks info --track <id>` 现附带 `pirelli_compounds` 字段 (soft/medium/hard
  -> C0-C5), 与 Iter-273 的 `/api/strategy/plan` 保持一致, 补齐 CLI 侧的选胎信息。

### 策略端点暴露 Pirelli 2026 选胎方案 (Iter-273)
- `/api/strategy/plan` 响应新增 `pirelli_compounds` 字段: 按赛道返回该场
  soft/medium/hard 对应的 C0-C5 具体配方 (来自此前未接入的 `pirelli_2026.py`)。
  例: monza → C2/C1/C0 (最硬), monaco → C5/C4/C3 (最软), 严格按 EA F1 2026 各场选胎。

### 输入向量维度注释全量对齐 (Iter-272)
- 全仓扫除 "37 维 / [0,1]^19 / [29:37] / 19 setup fields" 等陈旧引用:
  `causal.py`、`feature_importance.py`、`pareto.py`、`setup_analysis.py`、
  `surrogate.py`、`train.py` 全部改为 39 维输入 / 21 setup 字段 / [31:39] driver 段 / 41 个扰动。
- `feature_importance.py` 的 `FEATURE_NAMES` 经防御性断言验证 = 39 (= INPUT_DIM)。

### 修复训练物理一致性 loss 的 driver 向量错位 (Iter-271)
- **关键 bug**：`_DRIVER_VEC_START=29` / `_DRIVER_VEC_END=37` 硬编码, 假设
  SETUP_DIM=19。`active_aero_mode`/`x_mode_activations` 加入后 INPUT_DIM 37→39,
  driver 段实际在 [31:39]。旧值 [29:37] 会**覆盖末尾 2 维 track-context 且漏掉
  末尾 2 维 driver**, 使"AGGR 应快于 CONS"的物理一致性 loss 计算错误。
- 改为 `SETUP_DIM + TRACK_CONTEXT_DIM` / `INPUT_DIM` 动态派生；同步修正
  `online_correction.py` 的 `[0,1]^19` 与 outlier 阈值注释 (3.0s→5.0s)。
- 测试：`tests/model/test_train.py` 26 passed (训练循环验证)。

### 车手反馈中文叙事补全 (Iter-270)
- `brake_temp` / `tyre_temp_gradient` / `grip_consistency` 三个维度此前有中文
  标签但无中文叙事器, 落回通用 "方面：value。" 模板。现补全专属叙事函数并注册,
  20 个 `FEEDBACK_DIMENSIONS` 全部具备中文叙事。

### fuel_load 钳制回归测试 (Iter-269)
- 新增 `test_search_clamps_fuel_load_to_baseline`：基线 fuel_load=80kg 时, 优化器
  推荐值应保持 ~80kg 而非被推到 5kg 最小值。该测试在 Iter-267 修复前会失败
  (旧索引 18 误钳制 front_tyre_pressure, fuel_load 被自由优化到最小)。

### 模型层维度注释全面对齐 (Iter-268)
- `optimizer.py` / `setup_analysis.py` / `setup_physics_bridge.py` / `train.py` 中
  多处 "19 维 / 18 维 / 18 个参数" 注释未随 `active_aero_mode`+`x_mode_activations`
  加入(19→21 字段)而更新。已改为: 归一化空间 21 维、物理惩罚 20 维(fuel_load 除外)、
  `analyze_setup_contributions` 返回 20 个参数。

### 修复调教优化器 fuel_load 索引错位 (Iter-267)
- **关键 bug**：`_FUEL_LOAD_IDX = 18` 硬编码。`active_aero_mode`/`x_mode_activations`
  加入后 `fuel_load` 索引从 18 变为 20, 导致优化器把 `front_tyre_pressure`(索引 18)
  钳制到燃油基线值, 而 `fuel_load` 仍被自由优化到最小——既破坏了胎压优化, 又
  未修复"燃油被推到 5kg"的原始问题。现改为从 `ALL_SETUP_FIELDS()` 动态求索引。
- 维度注释同步：`setup_physics_bridge` 19→21 维 / 18→20 维, `batch.py` 19→21 字段。
- 测试容差 1e-6→1e-3（DE 随机优化胎耗代理差异 ~4e-6 属数值噪声）。

### 遥测分析时间戳缓存 (Iter-266)
- `TelemetryAnalytics` 新增惰性缓存 `_get_times()`/`_get_deltas()`：`compute_all`
  的 29 个分析各自重算时间戳与时间差 (各 O(n) 全帧扫描), 现整圈只算一次并复用,
  减少 ~8 次冗余 O(n) 扫描 (600 帧单圈 `compute_all` ~26.8ms)。

### 遥测分析 DRS 语义修正 (Iter-265)
- **`drs_analysis` 改用 `drs_active` (实际激活, m_drs)**：原 `_field_multi` 元组
  把幻影字段 `drs` 放首位, 实际落到 `drs_allowed` (仅"此区段允许"), 会把整个
  DRS 区段都计为"激活", 高估激活次数/时长/速度增益。改为优先 `drs_active`,
  与车手画像 `_drs_usage_efficiency` (Iter-261) 保持一致。

### 质量评分与 gap_filler 字段对齐 (Iter-264)
- **quality_score 幻影字段修复**：`_EXPECTED_RANGES` 用 `fuel_remaining`(对齐帧从不
  产出), 燃油范围校验永不触发。改为真实字段 `fuel_in_tank`, 并补 `fuel_remaining_laps` /
  `ers_store` / `ers_deploy_mode` 范围, 使 range_compliance 真正覆盖 F1 2026 关键通道。
- **gap_filler 默认字段对齐**：`ers_deploy_mode` 是离散模式(0-3), 误列在浮点插值
  字段(会被线性插值成小数); `fuel_remaining`→`fuel_remaining_laps`; `drs`→
  `drs_allowed`/`drs_active`; 新增 `ers_store` 平滑插值。

### UI 与文档一致性: 版本徽章 + 调教参数计数 (Iter-263)
- **仪表盘头部版本徽章**硬编码 `v0.1.0` → 改为 `v1.2.0`, 且健康检查时从
  API `version` 动态刷新, 避免后续版本升级再度陈旧。
- **调教参数计数 19→21 修正**：`active_aero_mode` + `x_mode_activations` 加入后
  实际 21 个字段, 但 `to_vector` docstring、dashboard "19 项"、`使用方法.md`
  "19 个参数" 均未同步。已全部修正并补充主动空动/X-Mode 说明。

### 文档一致性: 移除硬编码维度计数 (Iter-262)
- 反馈引擎/quality/__init__ 多处注释仍写死 "18/12/10 个维度", 与实际
  `FEEDBACK_DIMENSIONS` (现 20 维) 脱节。改为引用 `FEEDBACK_DIMENSIONS` 常量,
  避免后续新增维度时文档再度陈旧。

### 车手画像 DRS 使用效率修正 (Iter-261)
- **`_drs_usage_efficiency` 改用 `drs_active` (实际 DRS 激活, m_drs)**：原用
  `drs_allowed` (仅"此区段允许 DRS") 作代理, 会把"允许但未使用"也计为使用,
  高估 DRS 效率。现优先用激活状态, 无数据时回退 `drs_allowed`。

### analytics ERS 累计语义修正 (Iter-260b)
- **修复 `ers_sector_analysis`**：`ers_deployed_this_lap` 是累计能量(单调递增),
  原 `np.sum(dep_s[mask])` 会把扇区内所有累计值相加(数量级错误)。改为 `末-首`。
- **修复 `ers_recovery_efficiency_analysis`**：制动区部署量原 `np.sum(deploy)` 同样
  误作速率求和, 改为 `deploy[end-1]-deploy[start]`。
- **修复 `ers_overdeploy` 异常检测**：原读累计能量字段并与阈值 0.9 比较,
  会在几帧后恒为真(累计值>0.9 MJ)。改为读 `ers_deploy_mode` (0=none/1=medium/
  2=hotlap/3=overtake) 并判定 `>=2` (hotlap/overtake 持续窗口)。
- 测试：`test_detects_ers_overdeploy` 改用 `ers_deploy_mode=2`。

### 接入 ERS 扇区效率维度 (Iter-260)
- **修复 `_dim_ers_sector_efficiency` 死代码**：该维度 (函数 + NLG + 标签) 早已实现
  但从未接入 `rule_based_feedback` 构建器、也不在 `FEEDBACK_DIMENSIONS` 中, 且其
  依赖的 `values["ers_sector_efficiency"]` 从未被计算 → 永远无法出现。
- `extract_metrics` 现按 `lap_distance` 拆 3 扇区, 用 `ers_deployed_this_lap` 累计
  差 (部署) ÷ brake 代理 (回收) 计算各扇区效率, 供维度输出 `S1/S2/S3_eff`。
- 维度计数 19→20；测试 `test_ers_sector_efficiency_dimension_wired`。

### 模块衔接修复: ERS/DRS 字段对齐 + OpenAPI + EXE 静态资源 (Iter-259)
- **修复 ERS/DRS 字段命名错位**：aligner 产出 `ers_deployed_this_lap` /
  `ers_harvested_this_lap`, 但反馈引擎与 analytics 读的是幻影字段
  `ers_deployed` / `ers_harvested` / `ers_mgu_k_deploy` / `drs_zone`(从不产出),
  导致 ERS 部署/回收、DRS 区段分析**永远"数据不足"**。现已对齐并移除幻影字段。
- `ers_analysis` 修正累计语义: `m_ersDeployedThisLap` 是累计能量(单调递增),
  deploy_total 改为 `末值-首值`, 事件数用差分上升沿(原误作速率积分)。
- **修复 `/openapi.json` 500 (Swagger 不可用)**：`BatchFeedbackRequest` 原为
  `create_app` 内局部类, 在 `from __future__ import annotations` 下成为无法
  解析的 ForwardRef。提升到模块级。
- **移除 `/api/feedback/batch` 重复路由**：extended.py (Iter-183) 与 app.py
  (Iter-206) 各定义一次, 触发 Duplicate Operation ID 且旧版被遮蔽。保留新版权重。
- **修复 EXE 静态资源 404**：冻结环境下 UI 打包到 `sys._MEIPASS/static`,
  代码却按 `f1opt/ui/static` 定位 → EXE 中 dashboard/index 404。已按 frozen 分支定位。
- 测试：`test_ers_deployment_dimension_reads_aligned_field`。

### 内置 LLM 多反思自评 (Iter-258)
- **新增反射式 (reflective) 第二轮自评修正**：`llm_enhance` / `llm_enhance_async`
  在首轮回答后, 若 `F1OPT_LLM_REFLECTION=true` (新增 `Settings.llm_reflection`,
  默认关闭保持轻量), 会把首轮回答连同遥测证据回传给模型做"逐条核验数字是否
  有据可依 / 建议是否安全 / 粒度是否匹配"的自评, 返回修正后的最终答案。
- 新增 `REFLECTION_PROMPT_TEMPLATE` (prompts.py) + 第二轮 token 用量记录。
- 测试：`test_llm_enhance_reflection_refines_summary` (两轮调用)、
  `test_llm_enhance_no_reflection_by_default` (默认单轮)。

### 内置 LLM 尊重用户自定义模型 (Iter-257)
- **修复 `llm_model` 配置被静默忽略**：4 个 `llm_enhance*` 入口 + `preload_llm`
  一律硬编码 `_LLM_DEFAULT_MODEL`，用户通过 `LLM_MODEL` 环境变量或
  `Settings.llm_model` 指定的模型名从未生效。现改为 `config.llm_model or 默认`,
  云后端 (openai) 可切换到任意兼容模型 (如 gpt-4.1-mini / 本地代理模型)。
- 测试：`test_llm_enhance_honors_config_llm_model` (捕获 POST payload 断言 model)。

### 车手反馈接入 F1 2026 主动空力 (Iter-256)
- **新增 `active_aero_usage` 反馈维度 (第 19 维)**：反馈引擎此前对 2026 赛季
  招牌玩法主动空力 (X-Mode 低阻直道 / Z-Mode 高下压弯道) 完全无感——
  `col_multi` 未抽取 `active_aero_x/z`, 无任何维度反映切换节奏。现抽取并计算
  `active_aero_x/z_fraction` (激活帧占比), 按 F1 2026 规则 (Z 默认弯道 / X 仅直道)
  给出切换时机建议。
- `extract_metrics` 新增 `active_aero_mean_x/z` 与证据引用 (`sources`)。
- NLG 新增 `_narrate_active_aero_usage` 中文叙事 + `_DIM_LABEL_ZH` 标签；
  同时补上 `brake_temp` / `tyre_temp_gradient` / `grip_consistency` 三个此前缺失的中文标签。
- 测试：`test_active_aero_usage_dimension` (30%/70% 占比) + 无数据回退用例；
  维度计数 18→19。

### 遥测聚合分母修正 (Iter-255)
- **修复 `avg_ers_deploy` 分母错误**：ERS 累计值来自 CarStatus (20Hz)，却按
  CarTelemetry 的 `num_samples` (60Hz) 求平均，导致被稀释约 3×（与 Iter-254
  主动空力同源 bug）。现与 `avg_active_aero_x/z` 统一用独立的 `car_status_count`。
- `_LapState.active_aero_count` 更名 `car_status_count`（语义更清晰：CarStatus 样本数，
  同时服务于 ERS 与主动空力三字段）。
- 测试 `test_active_aero_averaged_and_exported` 扩展覆盖 `avg_ers_deploy`。

### Windows 兼容性
- **修复 CLI 入口点缺失**：添加 `[project.scripts]` 与 `cli.py` 的 `__main__` 块，
  修复 `f1opt` 命令不存在、以及 **EXE 打包后启动即退出** 的严重 bug。
- **移除已弃用的 ProactorEventLoop 显式设置**（Python 3.14+ 弃用）。
- **修复 `app.py` 的 `STARTUPINFO.dwFlags` 类属性错误**：该错误曾导致整个 API 层无法导入。
- **MemoryTracker 跨平台内存测量**：Windows 使用 `GetProcessMemoryInfo` (psapi)。
- **修复 `f1opt.spec` 的 `__spec_file__`**：改用 PyInstaller 正确的 `SPECPATH` 全局变量。

### F1 2026 阵容严格对齐 (10 队/20 车手 → 11 队/22 车手)
- 新增 **Cadillac** 车队 + Perez/Bottas 车手。
- Kick Sauber 正名 **Audi**。
- 修复 Racing Bulls 车手 ID 错位 (law/had)。
- 排位赛 Q1/Q2 淘汰数 5→6；赛季模拟器 22 车手 / 11 车队。

### 内置 LLM 车手反馈
- 同步反馈引擎维度计数 12→18（引擎已扩展但 docstring/测试停留在 12）。
- 修复 CLI `feedback` 命令调用不存在的 `engine.generate_feedback()` 方法。

### 遥测收集
- **架构重构**：recv 回调只解析 header（~1µs），body 解析移入异步 dispatch 循环，
  修复"recv 回调阻塞事件循环"的设计违规。
- 记录 Windows UDP 洪泛性能限制（25k pps 人工洪泛 ~60%，真实 60Hz 无影响）。

### 遥测分析
- 修复 `compute_all` 覆盖 bug：17 个分析方法（sector_timing/gear_usage/
  downforce_balance/brake_temp_balance/tyre_temp_gradient/fuel_per_sector 等）
  从未被全量入口调用，补齐为全部 28 个。

### 代码质量
- 修复 F821 未定义名（conversation/strategy 缺 Any、train 缺 Path、cli 缺 DriverProfile）。
- ruff 自动修复 32 处（未用 import/f-string/类型注解现代化）。
- 清理 F841 死代码（brake_model track_load、analytics fields/dt、corners med_frac）。

### EXE 构建
- `build.bat` 改为只装运行时依赖（不再为 EXE 安装 pytest/ruff/mypy）。

---

## 2026-08 第二轮优化 (整体性 + 工厂级 + 内置 LLM + UI)

### 内置轻量 LLM
- 修复 local 后端 (Ollama) 错误要求 API key 的门控 bug (内置 LLM 永远无法启用)。
- 添加 LLM 门控回归测试 (local 无需 key / openai 需 key)。

### F1 2026 严格对齐
- 新增主动空力 (X/Z-Mode) 分析：aligner 接入 m_activeAeroX/Z，analytics 新增
  active_aero_usage_analysis，compute_all 补齐为 29 项。
- 实时遥测 UI 新增主动空力指示器 (X-Mode 青 / Z-Mode 紫)。

### 调教优化
- 修复 search_setup 同 seed 非确定性：精英保留路径逐代跑 DE 但仅首代传 seed，
  改为每代派生 seed+gen，8 轮结果完全一致。

### 模块衔接
- 修复 f1opt train 硬编码 save=False (训练结果丢弃)，改为 --save/--no-save (默认保存)。
- 新增 f1opt teams list 命令 (暴露 11 车队 / 22 车手)。

### 工厂级质量
- mypy 配置 python_version 3.11 -> 3.12 (numpy 2.x 存根用 3.12 type 语法)。
- 全量回归：核心套件 3172 通过 / 0 失败。
- 安全扫描：无硬编码密钥/密码/令牌。

---

## 2026-08 第三轮优化 (点开就能用)

### 模块衔接 (关键修复)
- **修复 `f1opt serve` 遥测监听器未启动**：`cmd_serve` 此前硬编码
  `start_listener=False`，导致启动 API 后 UDP 遥测端口 (20777) 从未绑定、
  `/api/health` 恒报 `udp_listening:false`，F1 2026 游戏遥测无法接入。
  改为 `start_listener=True`，监听失败仍优雅降级 (API 保持可用)。
  实测 `f1opt serve` + `GET /api/health` 返回 `udp_listening:true`。

### 遥测收集 (性能关键修复)
- **修复 UDP 洪泛吞吐瓶颈 (唯一失败的压力测试)**：Motion body 解析从 ~86µs
  降至 **~13µs (6.6x)**。根因是每包 eager 构造 22 个 per-car 字典 (~58µs,
  GIL-bound)，而热路径 (aligner) 只读玩家单车。改为 `_LazyCarList` 惰性物化
  (按需构造单个车字典，保留 len/索引/迭代/变异契约)。
  `test_stress_udp_flood_6000_motion` 从 ~60% 投递 (阈值 75%) 提升为 **通过**。
  全量遥测套件 359 passed。

### 测试可靠性 (工厂级)
- **修复 e2e UDP 真实 socket 测试的发送时序**：`test_e2e_udp_listener_real_socket`
  此前同步连发 10 包无 yield，内核丢包导致只收到 1 包 (预存失败)。改为每包
  `await asyncio.sleep(0)` 让监听器 recv 回调排空 socket，测试稳定通过。

### 分发 (EXE 可下载)
- **发布 GitHub Release v1.1.0 (Windows EXE)**：从最新源码重建并上传
  `f1opt.exe` (55MB, PyInstaller, 含 serve 遥测修复 + 惰性解析) 至 Release，
  直达下载链接：
  https://github.com/JXTTNN/F1-/releases/download/v1.1.0/f1opt.exe
  (SHA256: 4A284EFDC0F9385FF2BAC9A51CD82EE0239A6D46E41EB05062E1D1476B627884)。
- README 补全 Windows/Linux 双平台下载入口。

### 遥测监听器稳健性 (工厂级, 修复测试套件挂起)
- **修复 `TelemetryListener.stop()` 挂起 bug**：stop 原用 sentinel 排在队列尾部
  等待 drain；当存在慢订阅者 (如 10s sleeper) 时，每个排队包都要等
  `_SUBSCRIBER_TIMEOUT`(5s)，导致 `test_stress_comprehensive.py` 整体挂起
  (~95s+)。改为直接 `cancel()` dispatch 任务即时退出。
  修复后 `test_stress_comprehensive.py` 从**挂起**变为 **187s 完成**
  (113 passed / 6 预存失败, 与本次改动无关)。
- `_unpack_body` 避免精确长度时的冗余字节拷贝 (工厂级微优化)。

### 输入校验 + 压力测试修复 (工厂级)
- **修复未知赛道被静默接受**：`f1opt predict/search/bayesian/validate` 与
  `POST /api/predict` 此前对未知 track_id 静默回退到默认圈速 (71.37s)，
  CLI 返回 0 / API 返回 200。现在 CLI 返回 1、API 返回 400。
- **修复 6 个预存压力测试失败**：
  - `test_concurrent_session_read_write` 使用已重命名的旧 API (add_message → add)。
  - `test_asyncio_with_subprocess` 用 `echo`(Windows 非可执行文件) → 改用 `sys.executable`。
  - `test_concurrent_search/feedback` 未考虑 20/min 限流 → 断言改为
    "全部响应 (200/429) 且至少 1 个成功"。
  - `test_cli_invalid_args_graceful_exit` / `test_api_404_on_unknown_track` 由输入校验修复。
  修复后 `test_stress_comprehensive.py` 125 项全绿 (无失败)。

### 实时遥测热路径性能 (关键)
- **`latest_unified_frame` 51x 提速**：该函数在 60Hz WS 广播路径上每包调用，
  原实现每次对 5 个源的 buffer 排序 (O(N log N)) 并为每字段构建全量样本列表
  (O(N·F))，随会话进行 buffer 增长到 ~5000 样本时单次耗时 **51.7ms**
  (已超 60Hz 16.7ms 预算，导致 UI 实时性随圈数恶化)。
  改为直接取每个源的最大时间样本 (O(S·F))，**1.0ms**，输出逐位等价。
  实测 5000 样本: 51.7ms → 1.0ms (51x)。

### 模块衔接 (F1 2026 主动空力 UI 修复)
- **修复 WS 帧投影缺失主动空力字段**：aligner 已产出 `active_aero_x/z`,
  UI 指示器也读取 `active_aero_x/z`, 但中间的 `_frame_to_ws` 投影漏掉了这两个
  字段, 导致 UI 的 X-Mode/Z-Mode 指示器**永远显示 "—"**。补上后 UI 指示器正常。
  新增 `test_frame_to_ws_includes_active_aero` 回归测试。
- **修复 lap 广播消息 `track_id` 硬编码 None**：`_emit_lap` 此前固定
  `track_id=None`, 现按 aggregator row 的 int8 track_id 解析, 未知时回退
  `state.current_track_id`, 与 `_feed_observation_buffer` 的解析逻辑一致。

### UI 点开即用 (智能分析中心打通)
- **默认 `f1opt serve` 挂载完整 App (核心 + 扩展路由)**：智能分析中心
  (`/dashboard.html`) 调用的 `/api/bayesian-search` / `/api/pareto-search` /
  `/api/compare/*` / `/api/weather/impact` / `/api/health/extended` 均在扩展
  路由内, 此前仅 `--extended` 才挂载, 导致默认 serve 下这些 tab **全部 404**。
  现在默认即完整 App, 实测默认 serve 下以上端点全部 200。
- `index.html` 头部新增「智能分析中心」链接, 与 `dashboard.html` 的「返回实时面板」
  形成双向导航。

### 调教搜索 (Pareto 单目标崩溃修复)
- **修复 `/api/pareto-search` 单目标崩溃**：`MultiObjectiveOptimizer.evaluate()`
  始终返回 `[lap_time, tire_wear_proxy]` (2 值), 但 `search()` 用用户传入的
  `objectives` 构造 ParetoFront; 当 `objectives=['lap_time']` (1 目标) 时崩溃
  `ValueError: values length 2 != objectives 1`。现归一化为规范双目标, 单目标
  请求返回 200。新增 `test_search_single_objective_does_not_crash` 回归测试。

### 车手反馈性能 (接线死代码优化)
- **接线 `col_multi` 批量字段提取 (Iter-229 死代码激活)**：`extract_metrics`
  此前用 `col()` 逐字段遍历帧 (33 次调用 → 33 趟 O(n) 扫描), 而 Iter-229 已实现
  的 `col_multi` (一趟 O(n) 提取全部字段) 从未被调用, 是死代码。现改为单次
  `col_multi()` 提取 32 字段, 移除死掉的 `col()`。600 帧实测 6.64ms → 5.65ms。
  feedback 315 + smoke 109 = 424 passed。

### 类型安全 (工厂级 mypy 收敛)
- **engine.py 轮胎分析段 mypy 错误 12 → 0**：`wears`/`temps`/`inner_temps`/
  `outer_temps` 列表此前混入 `None` (`list[float | None]`), 触发 ~12 处
  `float | None` 类型错误。改为「仅追加 float + 用 `len(list)==N` 判断」的
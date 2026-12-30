# 智能电表异常检测中的最小 RSI 闭环

这是可独立运行的 Python 源码仓库。模型、训练器、合成数据生成器、逐轮候选日志和实测权重全部在本地。没有外部服务、真实电表、控制指令或大模型 API。只需 CPU。核心问题是给定相同的训练预算，继承上一轮采样规则，能否让下一轮产生更好的模型？

## 1. 先看一轮，再从零运行

解压后进入包含本文件的目录。用 Python 3.12 新建虚拟环境。Windows 可用 `py -3.12 -m venv .venv` 和 `.venv\Scripts\activate.bat`（cmd），macOS 或 Linux 可用 `python3.12 -m venv .venv` 和 `source .venv/bin/activate`。参考环境为 Linux x86_64、Python 3.12.16、NumPy 2.3.5。依赖安装后可断网。

```bash
python demo.py reference 110 1
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --quick --out quick
python verify.py quick --against reference --replay
```

第一条命令只需标准库。把最后一个参数换成 4 可见四个候选都未获接受。快速模式只用种子 110，区间退化为单点，不能据此推断总体。正式复现用以下命令。输出目录必须为空或尚不存在，重复运行可换新目录名。

```bash
python run.py --out runs
python verify.py runs --against reference --replay
python analyze.py runs rerun-checks
```

只复核现有记录可用 `python verify.py reference --replay`。如需新增种子，可用 `python run.py --seeds 201 202 203 --out extra` 和 `python verify.py extra --replay`，不要把新增种子与原始 20 组混合。画图是可选项，执行 `python -m pip install -r requirements-plot.txt`，再执行 `python plot.py runs figures`。无兼容中文字体会输出英文图例。

## 2. 实验里的递归在哪里

- `meter.py` 独立生成 24 点窗口。总表与分表合计满足带噪声的近似平衡。总表可能出现尖峰、渐进漂移或读数停滞。异常标签只来自生成器。模型输入是 12 个统计量，隐藏层为 24、12 单元，输出一个异常概率。使用手写反向传播和小批量 SGD。
- `loop.py` 中 `Rule` 保存四组对数采样偏置 b 和修改步长 eta。两个量都能改变下一代候选。b 令训练分布与 PI × exp(b) 成比例。eta 控制编辑幅度，可由选中的子代继承，和网络学习率 0.09 是两个参数。
- `evolve` 只接收训练、诊断、选择集和初始权重。诊断信号按“正常、尖峰、漂移、停滞”排列，分别为截断后的误报压力与三种漏检率。归一化方向引导两支修改，另有沿用策略与随机探索。每支从同一父模型复制，训练 12 批。槽位 0 也训练，和拒绝全部候选后保留父模型的 `keep` 不同。
- `select` 在选择集上要求 FPR ≤ 0.06 且 J 严格超过父代 0.002 以上。J 是三种召回率的平均值减去两倍 FPR。合格者取 J 最大者，同分取较小槽号。无合格者保留父代权重和规则。外部评分函数、上限、更新算子结构、轮数不可改，属于受限的控制策略自适应实验。
- `run.py` 在每个种子的所有分支冻结后才生成测试集。原始比例、均衡、反馈错位、固定步长、每轮重置及完整闭环均运行 8 轮，每轮 4 支。每个源种子再接 3 个新任务，只迁移规则，在每个新任务做一次同预算的四选一。抽样单位是 20 个源种子，迁移任务先在源种子内取均值。
- `analyze.py` 是事后诊断。根据最终模型在选择集上的误报个数，为初始模型匹配阈值，并分开考察噪声与异常幅度。只读取存档，不改变训练。匹配阈值使用了完整模型的误报数，属于解释性对照。
- `test_loop.py` 覆盖数值梯度、数据、反馈干预、步长、重置、回退、候选门槛和压力条件。没有任何测试要求结果一定提升。

## 3. 文件与核验

| 文件 | 可核查内容 |
| --- | --- |
| reference/config.json | 种子、样本量、预算、运行环境和本次计时 |
| reference/trace_110.json 等 | 六种策略的父代、诊断、每个候选的偏置、采样率、分数、决策 |
| reference/weights_110.npz 等 | 完整闭环第 0 至 8 轮的六个参数数组及训练集标准化参数 |
| reference/trajectory.csv | 180 个完整闭环快照的事后测试与选择集轨迹 |
| reference/metrics.csv | 20 种子 × 7 模型 × 2 环境的最终指标和混淆矩阵 |
| reference/transfer.csv | 60 个新任务 × 4 种规则的单轮迁移结果 |
| reference/summary.json | 均值、样本标准差、成对差值、10,000 次 bootstrap 区间和胜平负 |
| checks/diagnostics.csv、.json | 匹配阈值、ROC AUC、同底样本的四种压力条件 |

候选拒绝原因中，`fpr` 表示越过误报上限，`gain` 表示改进不足，`lower_rank` 表示达标但有更优者，`selected` 表示选中。每条记录的 `chosen` 为零起始槽号或 null。分支 0、1、2、3 依次为沿用、放大、缩小和探索。固定采样组的四个槽使用相同配比和不同批次。

`verify.py` 重算汇总、检查 3,840 条候选决策并由存档权重重算测试指标。加 `--replay` 重训完整闭环所有 640 个候选。加 `--against reference` 将新跑的全部策略及迁移结果与参考值比较。参考记录不参与训练。浮点容差详见脚本。跨 CPU 或 BLAS 版本可能引起临界决策变化，先定位首个不同的种子、轮次和槽位，保留两次原始记录。不要用 python -O 禁用断言。

## 4. 结果与可证伪问题

20 个种子中，初始、完整、每轮重置的同分布平均 J 分别为 0.80953、0.81982、0.82052。完整闭环接受 56 轮，其中 14 轮只延续当前采样规则。没有证据说明继承规则稳定优于重置。压力集的完整闭环平均误报率达 41.30%，这些参数不适合部署。

重新运行前可先写下预测。若把正常组误报压力置零，哪类候选更可能越过上限？若把误报权重从 2 调到 4，固定均衡与原比例组的相对表现如何变化？可先用原始 CSV 重算固定模型的分数，再另开目录重跑修改后的选择规则。两者分别研究评价偏好与学习轨迹，回答的问题不同。变更后请保留原始参照，注明新配置，不把事后实验写成预设假设。

`STUDY.md` 提供手算、复核和新种子实验的个人记录表。`READING.md` 列出两份报告引用的论文及访问链接。

## 5. 实际复跑与额外验证

[validation/README.md](validation/README.md) 收录重新运行的终端日志、权重更新证据、反事实干预及 5 个新种子的完整结果。

```bash
python verify.py validation/extra --replay
python run.py --out runs
python verify_mechanism.py
```

补充脚本根据 `runs/` 内的原始 20 个种子的结果进行核验。运行后会新建 `mechanism/`。如果已经存在 `runs/`，可直接执行最后一条命令。新增实验的详细数值独立保存在 `validation/extra/`，与原始实验分开报告。

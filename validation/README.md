# 实际运行与补充核验

这里存放从初始代码重新运行得到的验证证据。原始参考结果位于仓库根目录的 reference/。

| 文件 | 内容 |
| --- | --- |
| reproduction.log | 20 个原始随机种子的复跑终端日志、8 项自动测试以及逐轮重训校验 |
| supplemental.log | 实际权重差、反事实干预和 5 个新种子的运行日志 |
| weight_transitions.csv | 160 个完整闭环轮次的真实参数变动和入选决策 |
| counterfactual.json | 固定父代与预算、修改反馈或控制器后的候选模型 |
| extra/ | 5 个新增随机种子的完整可复核结果 |

从根目录运行如下命令（Python 3.12，依赖参见 requirements.txt）。

```bash
python verify.py reference --replay
python verify.py validation/extra --replay
python run.py --out runs
python verify.py runs --against reference --replay
python verify_mechanism.py
```

最后一个程序在本地生成 mechanism/，已有目录需先改名或使用新工作目录，以保存原始运行记录。

结论：原始 20 组中，56 次接受均有实际权重变化，42 次同时更新控制器，30 次更新策略步长，104 次拒绝后父代完全保留。平均独立测试效用从 0.80953 升至 0.81982。5 个新增种子的均值从 0.80594 升至 0.80740。完整闭环尚未表现出稳定优于每轮重置控制器的证据。压力测试也显示误报风险，不能外推到真实电网部署。数据为合成数据。

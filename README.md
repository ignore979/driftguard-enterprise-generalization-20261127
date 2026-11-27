# DriftGuard 企业赛 · 2026-11-27 发布版

工业模型 CPU 续训与受控选模系统，适配 Contest Harness SDK **1.0.2** / `contest.harness.workspace.v2`。A 识别六类气体，B 预测轴承剩余寿命，C 预测发动机剩余寿命。平台通过宿主网关为 Harness 提供 PyTRiO Sampler；容器不直接连接 PyTRiO。

本版本由用户已评测的 11 月 24 日企业赛版本演进。原提交仍保留，新版本源码和镜像独立发布。

## 本次评测填写

| 字段 | 内容 |
|---|---|
| 模型类型 | 持久化 Sampler 微调权重 |
| 完整 Sampler 路径 | `trio://run_scjbk24nn6z0/sampler_weights/tri-c-20261126T150227-e3ac9f-sampler` |
| 训练记录链接 | https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/x5iowxdy |
| 源码仓库 | https://github.com/ignore979/driftguard-enterprise-generalization-20261127 |
| Harness 镜像 | 上传 `DriftGuard_企业赛_20261127_linux-amd64.tar` 后选择平台返回的新镜像条目 |
| PyTRiO API Key | 在赛事表单填写有权访问上述权重的账号密钥；不随本仓库分发 |

Sampler 完整路径来自实际 `save_weights_for_sampler` 返回值。`trio://.../weights/...-train` 是训练状态，不能替代 Sampler。平台镜像条目 ID、Docker image ID 和 TAR 文件 SHA256 是不同标识。

采用配置：[configs/enterprise_generalization_20261126.json](configs/enterprise_generalization_20261126.json)。训练和对照均已完成，实际采用的精简回复 Sampler 为独立 12 步微调的结果；另一个未采用对照也为独立 12 步，两组不是连续训练 24 步。

## 已验证的同口径结果

以下全部是**本地固定公开验证、Linux CPU 工件**，没有本轮新平台、隐藏或正式成绩。

| 指标 | 上一版 | 本版 |
|---|---:|---:|
| A Macro-F1 | 0.892679 | 0.892679 |
| A 准确率 | 96.6238% | 96.6238% |
| B RMSE / MAE（分钟） | 537.327779 / 428.631820 | 537.327779 / 428.631820 |
| C RMSE / MAE（循环） | 49.646196 / 35.041576 | **47.774415 / 33.549832** |
| C NASA 总分 | 3,003,983,776.40 | **2,310,159,540.56** |
| C 真实 RUL<50 RMSE | 21.456175 | **20.473452** |
| C 最差来源子集 RMSE | 60.387849 | **57.951225** |

175 项回归通过；A/B/C 各十轮 Linux 回放通过；只读、无网容器的 25,972 条预测一致性验证通过。新 Sampler 在相同 30 条 A/B/C 决策证据上保持 100% 门槛一致率与结构合规率，输出 Token 854→495；随后实际使用新权重各运行十轮，采用轨迹与工业预测指标保持一致。

工业模型收益来自 CPU 预测路径；Sampler 的已证实收益是回复更精简。A/B 未通过完整门槛的新候选没有采用。C 末轮允许 NASA 相对早期低风险点上升，但必须低于同面板原策略控制上限，并继续保护主指标、近失效、长寿命与最差工况；该取舍保留消融和日志。

## 镜像与入口

- 已验证镜像标签：`driftguard-generalization-control:20261126`
- TAR：`DriftGuard_企业赛_20261127_linux-amd64.tar`
- TAR SHA256：`576ca80b76892bcc80b89ff0f44dd52a07446a18de502a9dc393c512efb139f6`
- Linux/amd64，非 root 用户 `65534:65534`。
- 入口：`python3 /app/harness.py describe|train|predict`。
- 实现：[src/zhixun/contest_next_runtime.py](src/zhixun/contest_next_runtime.py)。

从镜像附件加载后验证：

```sh
docker load -i DriftGuard_企业赛_20261127_linux-amd64.tar
docker run --rm --read-only --network none driftguard-generalization-control:20261126 describe
```

本仓库根目录 Dockerfile 提供联网重建方法，包含相同工业运行源码、依赖版本、SDK 和策略环境变量：

```sh
docker build --platform linux/amd64 -t driftguard-generalization:source .
docker run --rm --read-only --network none driftguard-generalization:source describe
```

联网重建的系统包、基础镜像层和时间戳可能不同，不承诺与已验证 TAR 字节相同。`Dockerfile.evaluated` 记录已验证镜像的离线增量构建方式，它要求本地先具有 11 月 24 日基底镜像；完整已验证镜像以附件及 SHA256 为准。

## 测试、数据及复现

完整模型实验需要赛事授权 A/B/C 的 `train.jsonl`、`validation.jsonl`、`profile.json`、`checkpoint.npz` 和原始 manifest。保持原划分，训练侧设备留出与公开验证分开；不为缺失数据生成伪造输入。原始数据、检查点、凭据、缓存及历史大日志不上传到本仓库。

仅运行不依赖工业数据的 SDK 协议测试：

```sh
cd submission/official_sdk_1_0_2
python -m unittest tests.test_sdk tests.test_contract_regressions tests.test_transport_regressions -v
```

完整开发环境另见 `requirements.txt`、`requirements-pytrio.txt`。原工程 Windows 下使用 `.venv/Scripts/python.exe`，设置 `PYTHONPATH=src;.research-deps` 后运行：

```powershell
& .venv/Scripts/python.exe -B -X utf8 -m unittest discover -s tests -v
```

`scripts/run_generalization_study.py` 和 `scripts/run_c_guarded_readout.py` 保存先训练留出、再确认、再公开验证的实验过程；`scripts/run_next_sdk.py` 提供实际 SDK 回放与状态恢复；`scripts/run_c_pytrio.py` 执行真正的 PyTRiO 训练，`scripts/compare_takeover_samplers.py` 比较同一批决策证据。每个实验按既有 SwanLab 项目记录配置、数据/代码摘要、种子、指标、资源与采用结论。

实际训练：[SwanLab](https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/x5iowxdy)。原/新 Sampler 对照：[SwanLab](https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/uzaq9otv)。

第三方来源、SDK 和参考实现说明保留于 [NOTICE.md](NOTICE.md)、[SDK_SOURCE.json](SDK_SOURCE.json) 及 SDK 自带文档。所有结果应按实际数据面板与实验记录解释；不以本地代理指标代替平台得分。

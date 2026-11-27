# DriftGuard 企业赛 A 选模门槛修复对照

本分支是未完成平台验证的独立实验。完整设计、采用门槛与阶段限制见 [GATEFIX_EXPERIMENT.md](GATEFIX_EXPERIMENT.md)。原 main 与旧 release 保留以复现 v7。

固定 v7 持久化 Sampler 与增益校准训练，A 改为 Macro-F1 优先、准确率不下降、已有类别召回不归零；类别精确率/F1 风险仍记录。训练记忆和压缩上下文关闭。B/C 保留已评测方案。

运行：安装 requirements.txt，授权赛事数据放 data/A、B、C 并核验原始摘要。`.venv/Scripts/python.exe -m unittest discover -s tests -v`（198项通过）。`Dockerfile` 从运行依赖重建；`Dockerfile.evaluated` 从已评测 v7 镜像叠加完全相同源码用于本次实际归档。

本地固定公开面板：A F1 0.892678538/Accuracy 0.966237942；B RMSE 537.327778885/MAE 428.631819888 分钟；C Linux RMSE 47.774414888/MAE 33.549832305 循环。25,972条逐项容器预测一致性通过。这些不是平台隐藏分数。

原训练记录：https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/x5iowxdy

新一轮PyTRiO已训练12步，记录：https://swanlab.cn/@25165030/zhixun-school_from_813_1794808892434/runs/8p8bstr2 。为隔离门槛修复，本次不切换Sampler。所有失败候选仍保留实验记录。

不包含原始数据、凭据、浏览器配置和生成工件。原官方SDK及其NOTICE原样保留。SOURCE_SHA256.json核对源码字节；provenance/gatefix_build.json对应本次Docker归档。

# 首步核采样实验的离线复现包

《用相同随机字对照超导测量偏置与语言模型核采样前处理》的电子补充文件。解压 `qrng-replay.zip` 后，在包含本说明的目录运行命令。`SHA256SUMS` 列出包内其余每个文件的 SHA-256。在 macOS 上可先检查解压后的文件。

```bash
shasum -a 256 -c SHA256SUMS
```

## 离线核验测量与统计

原环境为 Python 3.13.2。首次配置统计环境时，在解压目录创建虚拟环境，再安装清单指定的版本。

```bash
python3.13 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

以下两条命令可离线运行。第一条从 700,000 个测量比特和种子重建提取池并核对账本。第二条重算全字域换词比例、偏置模型、分层命中率等结果，并与统计归档逐字节比较。

```bash
.venv/bin/python -B code/engineering.py verify
```

```bash
.venv/bin/python -IB code/revision_checks.py
```

`data/qz03_qrng_raw.json` 按采集次序保留 20 条任务的全部测量、服务器时间、费用和读出设置，已去掉任务与工作节点标识。`SHA256SUMS` 对应随稿副本。冻结的 `data/engineering/run-20261115/metadata.json` 中 `input_hashes.raw` 对应原平台导出。核验脚本识别这两个固定版本，并重新检查提取结果与随机字账本。

## 重放真实模型

如需执行模型前向，在同一环境安装工程依赖。

```bash
.venv/bin/python -m pip install -r requirements-engineering.txt
```

模型在公开仓库的固定提交 `7ae557604adf67be50417f59c2c2f167def9a775` 上，七个所需文件均与归档内容匹配。首次获取需要联网，也可以直接使用已有的匹配副本。[固定模型版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

```bash
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct \
  config.json generation_config.json model.safetensors merges.txt \
  tokenizer.json tokenizer_config.json vocab.json \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --local-dir model/qwen2.5-0.5b-instruct
```

模型加载前，重放脚本按 `metadata.json` 的 `model_hashes` 逐一校验七个文件。第一条命令用冻结实现重放 72 条正式请求并比对 1,728 个词元、双入口首步分布和三张表。第二条另外核验提前终止与有限池耗尽时的行为。

```bash
.venv/bin/python -IB code/replay_decoder.py
```

```bash
.venv/bin/python -IB code/revision_checks.py --model model/qwen2.5-0.5b-instruct
```

六条提示、请求、随机字和历史计时均在 `data/engineering/run-20261115/`。首步候选分布见 `data/engineering/decoder-replay-20261123.json`，新增数值见 `data/engineering/revision-checks-20261124.json`。单机时延来自原请求记录。本地重放核对生成行为。

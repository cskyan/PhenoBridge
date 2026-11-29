# PhenoBridge

[English](README.md) · [方法](docs/METHODS.md) · [数据格式](docs/DATA.md) · [复现流程](docs/REPRODUCIBILITY.md)

PhenoBridge 根据患者 HPO 表型，结合医学知识图谱、图注意力网络与表型特异性，为候选致病基因排序。

训练参数与评分配置位于 `configs/default.json`。

## 功能

- GAT 图编码、关系双线性预测和负采样训练。
- 信息量权重、多跳路径证据与相似度融合。
- GraphML、PrimeKG CSV 与标准 TSV 数据接口。
- 验证集选参、Top-k/MRR 评估及消融实验。
- 病例质控、可复现划分、统一标签边屏蔽和断点续跑。

## 安装与数据

Python 3.10+，在虚拟环境中执行：

```bash
python -m pip install -e ".[train]"
```

将一份 GraphML 图谱与 `DDD.dataset.tsv`、`MCRD.dataset.tsv` 放入 `data/source/`，执行：

```bash
phenobridge prepare --source data/source --output data/prepared
phenobridge experiment --prepared data/prepared --config configs/default.json --output runs/experiment
```

准备步骤检查 HPO 资源、执行病例质控，默认从 DDD 中保留 20% 作为验证集，相同表型与标签组合保持在同一子集。其余 DDD 病例及全部通过质控的 MCRD 病例用于测试。所有队列的直接表型—致病基因边统一屏蔽后再训练。独立验证集可通过 `prepare --validation 路径` 指定。

运行后会生成 `runs/experiment/summary.tsv`，同时保存逐病例排名、三种消融结果及验证集选择的融合权重。中断后在原实验命令末尾添加 `--resume`。输入格式见 [数据说明](docs/DATA.md)，运行步骤见 [复现流程](docs/REPRODUCIBILITY.md)。

已有模型可直接排名：

```bash
phenobridge rank --graph data/prepared/graph --model runs/experiment/model --selection runs/experiment/alpha.json --hpo HP:0001250 HP:0001263 --top-k 30 --output outputs/ranking.tsv
```

排名输出包括相似度、图评分和融合分数；默认评估包含完整模型、仅相似度与无信息量权重三种变体。

## 开发与发布

```bash
python -m pip install -e ".[train,dev]"
pytest -q
ruff check .
ruff format --check .
python -m build
```

采用 [Apache-2.0 许可证](LICENSE)，提供 GitHub Actions 和 [引用信息](CITATION.cff)。数据、权重及运行结果默认忽略；仓库地址：[cskyan/PhenoBridge](https://github.com/cskyan/PhenoBridge)。

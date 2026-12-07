# DAME

原始有限步收缩映射的 EEG / 语言跨域建模实验，包含逐轮监督、DE 重建、Broyden 式残差修正，以及 IRNO 借鉴机制的消融。

## 核心公式

$$z_{t+1}=W_\mu\bigl(R+s\,g_\varphi(z_t)\bigr)+b_\mu.$$

$$q=|s|\,\|W_\mu\|_2L_g<1.$$

这里的 `t` 是固定输入下的内部迭代次数，不是脑电物理时间。本轮使用 32 维潜变量、4 步完整反向传播；DAME 分类器读取迭代后的表示，没有直接读取 R 的分类旁路。
收缩保证固定输入的稳定性，不自动保证情绪分类正确或跨被试同类对齐。

## 最新核验结果

SEED-IV 四分类：高兴、悲伤、恐惧、中性。Session 1，15 名被试逐一留出，种子 3，14 个版本共 210 个模型。

| 方法 | 平均准确率 |
|---|---:|
| ERM | 62.19% |
| 原始 DAME | 62.54% |
| 关闭反馈 | 63.03% |
| 同类对齐 | 63.49% |
| Broyden 式残差 | 62.54% |
| 残差加对齐 | 63.19% |
| 逐轮分类监督 | 63.06% |
| 遮挡对照 | 63.09% |
| 逐轮分类加遮挡 | 63.36% |
| **逐轮 DE 重建，最好 DAME** | **64.78%** |
| 再加时间轴谱损失 | 64.35% |
| 再加固定多尺度 | 63.79% |
| 再改为自适应多尺度 | 62.24% |
| DMMR 参照实现 | 71.65% |

本组使用目标被试自身无标签统计量做 Min–Max 归一化，并按目标测试准确率选择 500 轮中的最佳轮次，主指标保留完整的 256 样本测试批次。**不能称为严格源域选模或盲测域泛化。**
DMMR 另有 400 轮源被试预训练，其他版本从头训练；单种子增益不能视为已确认的稳定优势。75% 是研究目标，尚未达到。

完整精度、比较区间及局限见 `results/aaai_de_20261125.json`。其他结果：Qwen2.5-7B 融合 DAME 88.23%，强制回流 85.69%；全参数 BERT DAME 77.69%；这些是不同协议的 MultiNLI 三分类实验，不与 EEG 直接排名。

## 目录

- `experiments/aaai_de_20261125/`：最新原始映射与 IRNO 消融，可准备数据、训练、检查核心公式与复算结果。
- `experiments/strict_eeg_20261123/`：此前严格协议的最小 DE 核心机制实验。
- `experiments/text_qwen7b/`、`text_qwen7b_forced/`、`text_bert/`：对应已审计实验的冻结代码。部分 campaign 仍保留当时的服务器目录布局，属于研究快照。
- `legacy_eeg/`：较完整的耦合、水循环、互助社会实现及历史版本。v19/v21 包含不同的锚点式收缩映射，不与最新原始映射混同。
- `results/`：已审计的结果摘要与来源审计文件 SHA256。
- `SOURCE_MANIFEST.json`：本次发布的冻结代码与结果来源哈希。

## 运行最新 EEG 实验

需要 Python 3.10+；正式训练需要 CUDA。PyTorch 请按设备安装匹配版本。

```bash
pip install -r DAME/requirements.txt
cd DAME/experiments/aaai_de_20261125
python fetch_official.py
python prepare_data.py --features-root /path/to/eeg_feature_smooth
python test_core.py
python campaign.py check
python campaign.py protocol
python campaign.py 1 dame
python campaign.py 1 irno_recon
python campaign.py 1 dmmr
```

`1` 是留出的目标被试编号；完整复现需轮换 1–15，并运行 campaign 中列出的全部 arms。DMMR 会先执行 400 轮预训练。正式模型选择明确使用目标标签；训练梯度不使用目标标签。

完整训练后复算：

```bash
python audit_results.py .
```

原始 SEED-IV 文件、处理后的数据、权重和预测数组均未上传。请通过数据集官方渠道获取数据。第三方 DMMR 源码不在本仓库重新分发；脚本按官方固定提交下载并校验 SHA256，使用时遵守其上游条款。

## 与相关工作的联系

- **DEQ**：固定点和残差诊断有关联；这里保留有限步展开，不使用隐式梯度。
- **IRNO**：借鉴逐轮检查与重建监督；谱损失作用在 DE 的时间轴，而非任意潜变量维度。
- **DeepONet**：查询式解码是待验证扩展。当前重建头为线性解码器，不能称为已实现 DeepONet。

参考：[DMMR](https://github.com/CodeBreathing/DMMR)，[DEQ](https://arxiv.org/abs/1909.01377)，[IRNO](https://arxiv.org/abs/2605.24041)，[DeepONet](https://arxiv.org/abs/1910.03193)。

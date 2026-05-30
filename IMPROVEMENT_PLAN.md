# 时序预测增强方案 — 频域 + 分解 + Patch

## 背景
基于微信公众号文章《时间序列预测增强方法总结：频域、分解、patch》，针对SQP的Sequence Tower和Transformer Tower进行三方向改进。

## 当前架构
- **Sequence Tower**: LSTM+Attention, 60天×35(或48)特征
- **Transformer Tower**: PyTorch Transformer Encoder, 60天×45特征, d_model=64, 8heads×3layers

## 三个方向及落地计划

### 1. 频域增强 (Frequency Domain)
**思路**: 股票价格有日/周/月周期，FFT/小波变换可以显式提取周期的频域特征。现有模型只用了时域特征，缺乏周期感知能力。

**落地**: 新增 `src/frequency_features.py` 模块
- 对价格序列做STFT(短时傅里叶变换)，提取主要频率分量
- 添加频域特征列到两个塔的特征工程中（5-8个新特征）：
  - 主导频率的幅度和相位
  - 高频/低频能量比
  - 5日/20日/60日频谱能量分布
- 特征维度扩展：Sequence 35→43, Transformer 45→53

**预期提升**: 捕捉周期性规律，特别是对周期股(黄金、化工、农业)

### 2. 序列分解增强 (Series Decomposition)
**思路**: 将价格序列分解为趋势+季节+残差，每个分量分别建模，类似Autoformer的渐进分解架构。现有模型直接对原始价格建模，趋势和噪音混在一起。

**落地**: 改进 `src/sequence_tower.py` 和 `src/transformer_tower_pytorch.py`
- 新增 `src/decomposition_layer.py` 模块
- 使用移动平均实现趋势-季节分解（轻量级，无需额外训练参数）
- Sequence Tower: LSTM前加分解层，分别对趋势分量和残差分量的embedding
- Transformer Tower: 输入嵌入时加入趋势/季节/残差三通道

**预期提升**: 分离趋势和噪音，减少过拟合，对趋势明显的股票效果更好

### 3. Patch机制 (Patch-based)
**思路**: PatchTST的核心思想——把长序列切成固定大小的patch，每个patch独立编码后再聚合。减少计算量同时保留局部模式。现有Transformer用60个时间步直接输入，对局部模式捕捉弱。

**落地**: 改进 `src/transformer_tower_pytorch.py`
- 新增 `src/patch_embedding.py` 模块
- 将60天序列切成 patch_len=10, stride=5 → 11个patch
- 每个patch通过线性投影→d_model维
- 加到现有Transformer Encoder之前（可选开关）
- 保留原有直接输入模式作为回退

**预期提升**: 更好地捕捉局部价格形态(头肩顶/双底等)，减少长序列中的噪声干扰

## 实施优先级
1. **频域特征** ⭐⭐⭐ — 纯特征工程，不改变模型结构，风险最小，见效最快
2. **序列分解** ⭐⭐ — 改动模型前向传播，需重新训练，但原理清晰
3. **Patch机制** ⭐ — 需要较大改动，且可能影响训练稳定性

## 改动文件清单
| 文件 | 改动类型 | 说明 |
|:-----|:---------|:-----|
| src/frequency_features.py | 新建 | 频域特征提取模块 |
| src/decomposition_layer.py | 新建 | 序列分解层 |
| src/patch_embedding.py | 新建 | Patch嵌入模块 |
| src/sequence_tower.py | 修改 | 特征添加频域+分解层 |
| src/transformer_tower_pytorch.py | 修改 | 特征添加频域+分解+Patch |
| config.yaml | 修改 | 新增开关配置 |
| retrain_all.py | 修改 | 适配新特征维度 |

## 训练计划
改动模型结构后需要重训全部137个模型。建议分批：
1. 先改特征工程(频域)，重训Sequence+Transformer
2. 对照回测检验效果
3. 效果好再加分解和Patch

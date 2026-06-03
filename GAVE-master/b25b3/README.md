# Multi-Treatment DragonNet

多元干预 DragonNet 模型，用于因果推断和个性化干预决策。

## 项目简介

本项目实现了多干预场景下的因果推断模型，支持4种弹窗干预策略的决策优化：

- **T0**: 无弹窗（对照组）
- **T1**: 优惠券弹窗
- **T2**: 余票提醒弹窗
- **T3**: 剔除增值服务弹窗

## 核心功能

- 🎯 **反事实预测**: 预测每种干预下的购买概率
- 📊 **ITE估计**: 估算个体处理效应（Individual Treatment Effect）
- 🔄 **倾向性得分**: 预测用户接受各干预的概率
- 💡 **最优策略推荐**: 自动推荐购买概率最高的干预策略

## 模型架构

```
输入特征 X
    │
    ▼
共享编码器 (3层 Dense, 200 units)
    │
    ├──► 倾向性头 (Softmax, 4 classes)
    │
    └──► 反事实输出头 × 4 (各预测一种干预下的购买概率)
```

## 快速开始

### 安装依赖

```bash
pip install tensorflow numpy
```

### 训练模型

```python
from multi_drag import train_model

# 训练并保存模型
model_path, input_dim = train_model()
```

### 加载模型并预测

```python
from multi_drag import load_and_predict
import numpy as np

# 准备特征数据
X = np.array([[...]])  # shape: (n_samples, 20)

# 预测
results = load_and_predict('saved_model/multi_dragonnet', X)

# 查看推荐策略
for i, rec in enumerate(results['recommendations']):
    print(f"样本{i}: 推荐 {rec['treatment']}, 购买概率 {rec['purchase_prob']:.4f}")
```

### 输出示例

```
样本  T0(无干预)  T1(优惠券)  T2(提醒)  T3(剔除增值)  推荐策略
 0     0.4892     0.5682     0.7692      0.4184     提醒(T2)
 1     0.3739     0.6195     0.4391      0.3951     优惠券(T1)
 2     0.5192     0.9118     0.8484      0.7065     优惠券(T1)
```

## 文件说明

```
├── src/
│   └── multi_drag.py      # 主模型代码
├── saved_model/           # 保存的模型（训练后生成）
│   ├── multi_dragonnet/
│   └── model_config.json
├── .gitignore
├── README.md
└── pyproject.toml
```

## 模型特点

1. **因果推断**: 使用 DragonNet 架构处理选择偏差
2. **多干预支持**: 同时支持4种干预类型的决策
3. **Target Regularization**: 防止过拟合的正则化技术
4. **倾向性得分**: 帮助诊断样本偏差

## 损失函数

```
Total Loss = Factual_Loss + α·Target_Reg + β·Propensity_Loss
```

- **Factual_Loss**: 二分类交叉熵损失（IPW加权）
- **Target_Reg**: 目标正则化
- **Propensity_Loss**: 倾向性得分分类损失

## 评估指标

- `treatment_accuracy`: 干预类型预测准确率
- `outcome_auc`: 购买概率预测的 AUC

## 依赖

- Python >= 3.8
- TensorFlow >= 2.x
- NumPy

## License

MIT

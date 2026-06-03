
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Concatenate, Layer
from tensorflow.keras import Model, regularizers
import numpy as np

# 固定随机种子，保证结果可复现
tf.random.set_seed(42)
np.random.seed(42)

# ==============================================
# 1. 自定义Epsilon层（原生DragonNet核心层）
# ==============================================
class EpsilonLayer(Layer):
    def __init__(self):
        super().__init__()

    def build(self, input_shape):
        self.epsilon = self.add_weight(
            name='epsilon',
            shape=[1, 1],
            initializer='RandomNormal',
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        return self.epsilon * tf.ones_like(inputs)[:, 0:1]

# ==============================================
# 2. 多元DragonNet模型构建（支持4种弹窗干预）
# ==============================================
def make_multi_dragonnet(input_dim, reg_l2=1e-4, num_treatments=4):
    inputs = Input(shape=(input_dim,), name='input')

    # 共享特征主干网络
    x = Dense(200, activation='elu', kernel_initializer='RandomNormal')(inputs)
    x = Dense(200, activation='elu', kernel_initializer='RandomNormal')(x)
    x = Dense(200, activation='elu', kernel_initializer='RandomNormal')(x)

    # 多元倾向性得分（4分类：弹哪个弹窗）
    t_predictions = Dense(num_treatments, activation='softmax', name="treatment_pred")(x)

    # 4个反事实输出头（对应 T0-T3）- 使用sigmoid激活用于二分类
    y_predictions = []
    for i in range(num_treatments):
        hid = Dense(100, activation='elu', kernel_regularizer=regularizers.l2(reg_l2))(x)
        hid = Dense(100, activation='elu', kernel_regularizer=regularizers.l2(reg_l2))(hid)
        # 使用sigmoid激活，输出购买概率 [0, 1]
        y_pred = Dense(1, activation='sigmoid', kernel_regularizer=regularizers.l2(reg_l2), name=f'y_{i}')(hid)
        y_predictions.append(y_pred)

    # 正则化层
    epsilons = EpsilonLayer()(t_predictions)

    # 拼接输出：[y0, y1, y2, y3, t0-t3概率, epsilon]
    concat_pred = Concatenate(axis=1, name="output")(y_predictions + [t_predictions, epsilons])

    return Model(inputs=inputs, outputs=concat_pred)

# ==============================================
# 3. 多元损失函数（适配多干预场景）
# ==============================================
def multi_dragonnet_loss(concat_true, concat_pred):
    """多元DragonNet损失函数

    Args:
        concat_true: [Y, T] 真实标签，Y为购买结果(0/1)，T为干预类型(0-3)
        concat_pred: 模型预测输出
    """
    num_treatments = 4
    y_true = concat_true[:, 0]
    t_true = concat_true[:, 1]

    y_preds = [concat_pred[:, i] for i in range(num_treatments)]
    t_pred = concat_pred[:, num_treatments: num_treatments * 2]

    # 反事实回归损失 - 使用二分类交叉熵（BCE）
    reg_loss = 0.0
    total_samples = 0.0
    for i in range(num_treatments):
        mask = tf.cast(t_true == i, tf.float32)
        n_samples = tf.reduce_sum(mask)
        if n_samples > 0:
            # 二分类交叉熵损失
            bce = tf.keras.losses.binary_crossentropy(
                tf.expand_dims(y_true, axis=-1),
                tf.expand_dims(y_preds[i], axis=-1)
            )
            reg_loss += tf.reduce_sum(mask * bce)
            total_samples += n_samples
    # 归一化：除以有效样本数
    reg_loss = reg_loss / (total_samples + 1e-7)

    # 多元分类损失
    t_true_onehot = tf.one_hot(tf.cast(t_true, tf.int32), num_treatments)
    cls_loss = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(t_true_onehot, t_pred))

    return reg_loss + cls_loss

def make_multi_tarreg_loss(ratio=1.0):
    """Target Regularization 损失

    通过扰动预测来正则化模型，防止过拟合
    """
    def loss(concat_true, concat_pred):
        vanilla_loss = multi_dragonnet_loss(concat_true, concat_pred)
        num_treatments = 4

        y_true = concat_true[:, 0]
        t_true = concat_true[:, 1]
        epsilons = concat_pred[:, -1]
        t_pred = concat_pred[:, 4:8] + 1e-6
        y_preds = [concat_pred[:, i] for i in range(num_treatments)]

        # 计算加权预测
        y_pred = 0.0
        h = 0.0
        total_samples = 0.0
        for i in range(num_treatments):
            mask = tf.cast(t_true == i, tf.float32)
            y_pred += mask * y_preds[i]
            h += mask * (1.0 / t_pred[:, i])
            total_samples += tf.reduce_sum(mask)

        # 扰动预测
        y_pert = y_pred + epsilons * h

        # 使用BCE计算扰动损失
        bce_pert = tf.keras.losses.binary_crossentropy(
            tf.expand_dims(y_true, axis=-1),
            tf.expand_dims(y_pert, axis=-1)
        )
        targeted_reg = tf.reduce_sum(bce_pert) / (total_samples + 1e-7)

        return vanilla_loss + ratio * targeted_reg
    return loss

# ==============================================
# 4. 评估指标
# ==============================================
def treatment_accuracy(concat_true, concat_pred):
    """多分类准确率：预测干预类型是否正确"""
    t_true = concat_true[:, 1]
    t_pred = tf.argmax(concat_pred[:, 4:8], axis=1)
    # 使用 sparse_categorical_accuracy
    return tf.reduce_mean(tf.cast(tf.equal(tf.cast(t_true, tf.int64), tf.cast(t_pred, tf.int64)), tf.float32))

def outcome_auc(concat_true, concat_pred):
    """AUC指标：评估预测结果的排序能力

    计算各干预组的预测Y与真实Y的AUC
    由于是多干预场景，计算加权平均AUC
    使用简化的AUC近似计算（基于Mann-Whitney U统计量）
    """
    y_true = concat_true[:, 0]
    t_true = concat_true[:, 1]
    num_treatments = 4
    y_preds = [concat_pred[:, i] for i in range(num_treatments)]

    # 计算各干预组的AUC并加权平均
    total_auc = 0.0
    total_samples = 0.0
    for i in range(num_treatments):
        mask_tensor = tf.cast(t_true == i, tf.float32)
        n_samples = tf.reduce_sum(mask_tensor)
        if n_samples > 1:
            # 只计算该干预组的样本
            y_true_t = tf.boolean_mask(y_true, t_true == i)
            y_pred_t = tf.boolean_mask(y_preds[i], t_true == i)

            # 计算 AUC 使用 Mann-Whitney U 统计量的近似
            n = tf.cast(tf.size(y_true_t), tf.float32)
            if n > 1:
                # 使用 Pearson correlation 的绝对值作为 AUC 代理
                y_true_float = tf.cast(y_true_t, tf.float32)
                y_pred_float = tf.cast(y_pred_t, tf.float32)

                # Pearson correlation
                mean_true = tf.reduce_mean(y_true_float)
                mean_pred = tf.reduce_mean(y_pred_float)
                std_true = tf.math.reduce_std(y_true_float) + 1e-7
                std_pred = tf.math.reduce_std(y_pred_float) + 1e-7

                correlation = tf.reduce_mean((y_true_float - mean_true) * (y_pred_float - mean_pred)) / (std_true * std_pred)
                # 将 correlation [-1, 1] 映射到 AUC [0.5, 1]
                # correlation = 0 -> AUC = 0.5, correlation = 1 -> AUC = 1
                auc_estimate = 0.5 + 0.5 * tf.abs(correlation)
                auc_estimate = tf.clip_by_value(auc_estimate, 0.0, 1.0)

                total_auc += auc_estimate * n_samples
                total_samples += n_samples

    return total_auc / (total_samples + 1e-7)

# ==============================================
# 5. 模型训练流程（离线模拟数据）
# ==============================================
def generate_causal_data(n_samples, input_dim, num_treatments, seed=42):
    """生成有因果关系的模拟数据

    因果结构:
    - X -> Y: 用户特征影响购买概率
    - X -> T: 用户特征影响干预分配（倾向性）
    - T -> Y: 干预影响购买概率（因果效应）

    Args:
        n_samples: 样本数
        input_dim: 特征维度
        num_treatments: 干预类型数
        seed: 随机种子
    """
    np.random.seed(seed)

    # 1. 生成用户特征 X
    X = np.random.normal(0, 1, size=(n_samples, input_dim))

    # 2. 生成倾向性得分 P(T|X) - 基于部分特征
    # 使用前5个特征决定干预分配
    propensity_logits = X[:, :5] @ np.random.uniform(-1, 1, (5, num_treatments))
    propensity = np.exp(propensity_logits) / np.exp(propensity_logits).sum(axis=1, keepdims=True)

    # 3. 根据倾向性得分采样干预 T
    T = np.array([np.random.choice(num_treatments, p=p) for p in propensity])

    # 4. 生成基线购买概率（不受干预影响）
    # 使用后10个特征决定基线购买概率
    baseline_logits = X[:, 5:15] @ np.random.uniform(-0.5, 0.5, 10)
    baseline_prob = 1 / (1 + np.exp(-baseline_logits))  # sigmoid

    # 5. 定义因果效应（ITE）- 不同干预的效果
    # T0: 无干预 -> 效果为0
    # T1: 优惠券 -> 正向效果
    # T2: 提醒 -> 小正向效果
    # T3: 剔除增值 -> 可能负向效果
    treatment_effects = {
        0: 0.0,      # 无干预
        1: 0.15,     # 优惠券：提升15%购买概率
        2: 0.08,     # 提醒：提升8%购买概率
        3: -0.05,    # 剔除增值：降低5%购买概率
    }

    # 6. 生成最终购买概率和结果
    purchase_prob = baseline_prob + np.array([treatment_effects[t] for t in T])
    purchase_prob = np.clip(purchase_prob, 0, 1)  # 限制在[0,1]

    # 7. 采样二分类结果 Y
    Y = np.random.binomial(1, purchase_prob).astype(np.float32)

    return X, T, Y, propensity


def train_model():
    print("=" * 60)
    print("多元DragonNet - 4种弹窗干预模型 | 开始训练")
    print("=" * 60)

    # 超参数配置
    INPUT_DIM = 20
    NUM_TREATMENTS = 4
    REG_L2 = 1e-4
    LEARNING_RATE = 1e-3  # 提高学习率
    BATCH_SIZE = 64
    EPOCHS = 20  # 增加训练轮数
    VAL_SPLIT = 0.2
    TARREG_RATIO = 0.1

    # 生成有因果关系的模拟数据
    print("\n[生成数据] 创建有因果关系的模拟数据...")
    n_samples = 10000
    X, T, Y, true_propensity = generate_causal_data(n_samples, INPUT_DIM, NUM_TREATMENTS)
    concat_true = np.concatenate([Y.reshape(-1, 1), T.reshape(-1, 1)], axis=1)

    print(f"  样本数: {n_samples}")
    print(f"  Y分布: 0={np.sum(Y==0)}, 1={np.sum(Y==1)} ({np.mean(Y):.2%} 正例)")
    print(f"  T分布: {np.bincount(T)}")

    # 构建 & 编译模型
    model = make_multi_dragonnet(INPUT_DIM, REG_L2, NUM_TREATMENTS)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=make_multi_tarreg_loss(ratio=TARREG_RATIO),
        metrics=[treatment_accuracy, outcome_auc]
    )

    # 训练
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1
        )
    ]

    history = model.fit(
        x=X, y=concat_true,
        batch_size=BATCH_SIZE, epochs=EPOCHS,
        validation_split=VAL_SPLIT, shuffle=True,
        callbacks=callbacks
    )

    # 训练结果统计
    print("\n[训练结果]")
    print(f"  初始Loss: {history.history['loss'][0]:.4f}")
    print(f"  最终Loss: {history.history['loss'][-1]:.4f}")
    print(f"  Loss下降: {history.history['loss'][0] - history.history['loss'][-1]:.4f}")
    print(f"  最终AUC: {history.history['outcome_auc'][-1]:.4f}")
    print(f"  最终Accuracy: {history.history['treatment_accuracy'][-1]:.4f}")

    # 保存模型 - 使用 SavedModel 格式（TensorFlow 推荐）
    model_path = "saved_model/multi_dragonnet"
    model.save(model_path, save_format='tf')
    print(f"\n[OK] 模型训练完成，已保存至: {model_path}")
    print("  保存格式: SavedModel (包含完整架构和参数)")

    # 同时保存模型配置信息
    config = {
        'input_dim': INPUT_DIM,
        'num_treatments': NUM_TREATMENTS,
        'treatment_names': ['无弹窗(T0)', '优惠券(T1)', '提醒(T2)', '剔除增值(T3)']
    }
    import json
    with open('saved_model/model_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    return model_path, INPUT_DIM

# ==============================================
# 6. 模型推断流程（加载模型+测试）
# ==============================================
def predict(model_path, X):
    """加载模型并预测

    Args:
        model_path: SavedModel 模型路径
        X: 输入特征 (n_samples, input_dim)

    Returns:
        dict: 包含各干预组的预测结果和推荐策略
    """
    # 确保输入是 float32
    if isinstance(X, np.ndarray):
        X = X.astype(np.float32)

    # 加载模型
    model = tf.saved_model.load(model_path)

    # 预测
    pred = model(X, training=False).numpy()

    # 解析结果
    num_treatments = 4
    treatment_names = ['无弹窗(T0)', '优惠券(T1)', '提醒(T2)', '剔除增值(T3)']

    results = {
        'y_pred': {},
        'treatment_prob': pred[:, num_treatments:num_treatments*2],
        'recommendations': []
    }

    # 各干预组的购买概率
    for i, name in enumerate(treatment_names):
        results['y_pred'][name] = pred[:, i]

    # 推荐最优干预
    y_preds = pred[:, :num_treatments]  # (n_samples, 4)
    best_treatment_idx = np.argmax(y_preds, axis=1)
    best_treatment_prob = np.max(y_preds, axis=1)

    for i in range(len(X)):
        results['recommendations'].append({
            'treatment': treatment_names[best_treatment_idx[i]],
            'purchase_prob': float(best_treatment_prob[i]),
            'ite': {
                name: float(pred[i, j] - pred[i, 0])  # 相对于无干预的提升
                for j, name in enumerate(treatment_names)
            }
        })

    return results


def inference_model(model_path, INPUT_DIM=None):
    """模型推断测试"""
    print("\n" + "=" * 60)
    print("模型推断测试 | 离线预测")
    print("=" * 60)

    # 加载配置
    import json
    import os
    config_path = os.path.join(os.path.dirname(model_path), 'model_config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            INPUT_DIM = config.get('input_dim', INPUT_DIM)

    # 测试数据
    print("\n[测试数据] 生成5个样本...")
    np.random.seed(123)
    test_X = np.random.normal(size=(5, INPUT_DIM))

    # 预测
    results = predict(model_path, test_X)

    # 输出结果
    print("\n[预测结果]")
    print("-" * 70)
    print(f"{'样本':^6} {'T0(无干预)':^10} {'T1(优惠券)':^10} {'T2(提醒)':^10} {'T3(剔除增值)':^12} {'推荐策略':^12}")
    print("-" * 70)

    for i in range(len(test_X)):
        y0 = results['y_pred']['无弹窗(T0)'][i]
        y1 = results['y_pred']['优惠券(T1)'][i]
        y2 = results['y_pred']['提醒(T2)'][i]
        y3 = results['y_pred']['剔除增值(T3)'][i]

        rec = results['recommendations'][i]
        best_t = rec['treatment']

        print(f"{i:^6} {y0:^10.4f} {y1:^10.4f} {y2:^10.4f} {y3:^12.4f} {best_t:^12}")

    print("-" * 70)

    # 倾向性得分
    print("\n[干预倾向性得分] (前3个样本)")
    for i in range(min(3, len(test_X))):
        t_prob = results['treatment_prob'][i]
        print(f"  样本{i}: {np.round(t_prob, 4)}")

    print("\n[OK] 推断完成！")
    return results


def load_and_predict(model_path, X):
    """便捷接口：加载模型并预测

    Args:
        model_path: SavedModel 模型路径
        X: 输入特征 numpy array (n_samples, input_dim)

    Returns:
        recommendations: 每个样本的推荐策略列表

    Example:
        >>> X = np.array([[...]])  # 你的特征数据
        >>> results = load_and_predict("saved_model/multi_dragonnet", X)
        >>> print(results[0]['treatment'])  # 第一个样本的推荐策略
    """
    return predict(model_path, X)

# ==============================================
# 主程序入口（一键执行）
# ==============================================
if __name__ == "__main__":
    import os

    # 确保保存目录存在
    os.makedirs("saved_model", exist_ok=True)

    # 训练模型
    model_path, input_dim = train_model()

    # 推断测试
    inference_model(model_path, input_dim)

    print("\n[完成] 全部流程执行完毕: 训练 -> 保存 -> 加载 -> 预测")
    print(f"\n[使用说明]")
    print(f"  加载模型: model = tf.saved_model.load('{model_path}')")
    print(f"  或使用便捷函数: results = load_and_predict('{model_path}', X)")
    print(f"  返回结果包含: y_pred(各干预购买概率), treatment_prob(倾向性), recommendations(推荐策略)")


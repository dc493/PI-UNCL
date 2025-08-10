import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from netCDF4 import Dataset
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, TimeDistributed, ConvLSTM2D, \
    RepeatVector, Reshape, Lambda
from tensorflow.keras.models import Model
import scipy.io as sio
from sklearn.metrics import r2_score
import tensorflow as tf

def physics_informed_loss(y_true, y_pred):
    # 掩码陆地区域（y_true[..., 0] 是 Hs，如果 Hs 非正视为陆地）
    mask = tf.cast(y_true[..., 0] > 0.005, tf.float32)  # 海洋区域为1，陆地为0
    mask3d = mask[..., tf.newaxis]

    # === 1. 数据驱动损失（原始MSE，只在海洋区域）===
    mse_loss = tf.reduce_sum(mask3d * tf.square(y_true - y_pred)) / tf.reduce_sum(mask3d)

    # === 2. 物理残差（反归一化后计算 WEF_physical） ===
    # 先反归一化 Hs_pred 和 T_pred
    Hs_pred_real = y_pred[..., 0] * output_scalers[0].scale_[0] + output_scalers[0].mean_[0]
    T_pred_real = y_pred[..., 1] * output_scalers[1].scale_[0] + output_scalers[1].mean_[0]
    WEF_true_real = y_true[..., 2] * output_scalers[2].scale_[0] + output_scalers[2].mean_[0]

    # 根据物理公式计算 WEF
    WEF_physical_real = 0.56 * tf.square(Hs_pred_real) * T_pred_real

    # 物理残差
    physics_residual = WEF_true_real - WEF_physical_real

    wef_std = output_scalers[2].scale_[0]  # WEF 的标准差
    # === 3. 归一化物理残差（只除以 WEF 的 std）===
    physics_residual_norm = physics_residual / wef_std

    # 物理损失（海洋区域均方差）
    physics_loss = tf.reduce_sum(mask * tf.square(physics_residual_norm)) / tf.reduce_sum(mask)

    lambda_phy = 0.1669
    # === 4. 总损失 ===
    total_loss = (1-lambda_phy) *mse_loss + lambda_phy * physics_loss

    return total_loss


# === 1. 数据加载 ===
# 加载风场数据（u10, v10）
ds_wind = Dataset(r"/home/caywck/daichao/python_code/new_paper/wind_china_2024.nc")
u10 = ds_wind["u10"][:, ::2, ::2][:, :72, :64]  # 降采样并裁剪
v10 = ds_wind["v10"][:, ::2, ::2][:, :72, :64]

# 加载波浪场数据（Hs）
ds_wave = Dataset(r"/home/caywck/daichao/python_code/new_paper/wave_china_2024.nc")
Hs = ds_wave["swh"][:][:, :72, :64]  # 裁剪
Hs = np.nan_to_num(Hs, nan=0.0)  # 处理NaN值
T = ds_wave["mwp"][:][:, :72, :64]  # 裁剪
T = np.nan_to_num(T, nan=0.0)  # 处理NaN值

WEF = 0.56 * Hs**2 * T
# === 2. 数据预处理 ===
input_timesteps = 18  # 输入步长
output_timesteps = 12  # 预测步长

# 准备输入X和输出y
X, y = [], []
for i in range(input_timesteps, len(u10) - output_timesteps + 1):
    # 输入：
    X.append(np.concatenate([
        u10[i - input_timesteps:i, :, :, np.newaxis],  # (input_timesteps, H, W, 1)
        v10[i - input_timesteps:i, :, :, np.newaxis],  # (input_timesteps, H, W, 1)
        Hs[i - input_timesteps:i, :, :, np.newaxis],  # (input_timesteps H, W, 1)
        T[i - input_timesteps:i, :, :, np.newaxis]
    ], axis=-1))  # 合并后形状：(input_timesteps, H, W, 4)

    # 输出：
    y.append(np.concatenate([
        Hs[i:i + output_timesteps, :, :, np.newaxis],  # (output_timesteps, H, W, 1)
        T[i:i + output_timesteps, :, :, np.newaxis],
        WEF[i:i + output_timesteps, :, :, np.newaxis]
    ], axis=-1))  # 合并后形状：(input_timesteps, H, W, 3)


X = np.array(X)  # (N, input_timesteps, 72, 64, 4)
y = np.array(y)  # (N, output_timesteps, 72, 64, 3)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, shuffle=False)
# 第二次分割：临时测试对半分为验证集和测试集
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, shuffle=False)

# === 3. 数据标准化 ===
# === 输入归一化（u10, v10, Hs, T 共4通道） ===
input_scalers = []
for channel in range(X.shape[-1]):
    scaler = StandardScaler()
    X_train[..., channel] = scaler.fit_transform(
        X_train[..., channel].reshape(-1, 1)
    ).reshape(X_train.shape[:-1])
    X_val[..., channel] = scaler.transform(
        X_val[..., channel].reshape(-1, 1)
    ).reshape(X_val.shape[:-1])
    X_test[..., channel] = scaler.transform(
        X_test[..., channel].reshape(-1, 1)
    ).reshape(X_test.shape[:-1])
    input_scalers.append(scaler)

# === 输出归一化（Hs, T, WEF 共3通道） ===
output_scalers = []
for channel in range(y.shape[-1]):
    scaler = StandardScaler()
    y_train[..., channel] = scaler.fit_transform(
        y_train[..., channel].reshape(-1, 1)
    ).reshape(y_train.shape[:-1])
    y_val[..., channel] = scaler.transform(
        y_val[..., channel].reshape(-1, 1)
    ).reshape(y_val.shape[:-1])
    y_test[..., channel] = scaler.transform(
        y_test[..., channel].reshape(-1, 1)
    ).reshape(y_test.shape[:-1])
    output_scalers.append(scaler)



def build_multi_step_unet_convlstm(input_shape, output_steps):
    inputs = Input(shape=input_shape)  # (input_timesteps, 72, 64, 4)

    # ===== 编码器部分 =====
    x1 = TimeDistributed(Conv2D(16, (3, 3), activation='relu', padding='same'))(inputs)
    x1 = TimeDistributed(Conv2D(16, (3, 3), activation='relu', padding='same'))(x1)
    p1 = TimeDistributed(MaxPooling2D((2, 2)))(x1)  # (12, 36, 32, 32)

    x2 = TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same'))(p1)
    x2 = TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same'))(x2)
    p2 = TimeDistributed(MaxPooling2D((2, 2)))(x2)  # (12, 18, 16, 64)

    # ===== ConvLSTM 提取时序特征 =====
    x3 = ConvLSTM2D(64, (3, 3), activation='relu', padding='same', return_sequences=True)(p2)  # (12, 18, 16, 128)
    x3 = x3[:, -output_steps:, :, :, :]  # (6,18,16,128)

    # ===== 解码器部分 =====
    u1 = TimeDistributed(UpSampling2D((2, 2)))(x3)  # (None, 6, 36, 32, 128)

    # 提取编码器中间层最后一帧
    x2_last = x2[:, -1:, :, :, :] # (None, 36, 32, 64)
    x2_last_rep = tf.tile(x2_last, [1, output_steps, 1, 1, 1])

    c1 = concatenate([u1, x2_last_rep])  # (None, 6, 36, 32, 192)
    c1 = TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same'))(c1)
    c1 = TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same'))(c1)

    u2 = TimeDistributed(UpSampling2D((2, 2)))(c1)  # (None, 6, 72, 64, 64)

    x1_last = x1[:, -1:, :, :, :]  # (None, 72, 64, 32)
    x1_last_rep = tf.tile(x1_last, [1, output_steps, 1, 1, 1])

    c2 = concatenate([u2, x1_last_rep])  # (None, 6, 72, 64, 96)
    c2 = TimeDistributed(Conv2D(16, (3, 3), activation='relu', padding='same'))(c2)
    c2 = TimeDistributed(Conv2D(16, (3, 3), activation='relu', padding='same'))(c2)

    # 最后一层：输出3通道（Hs, T, WEF）
    outputs = TimeDistributed(Conv2D(3, (1, 1), activation='linear', padding='same'))(c2)

    return Model(inputs=inputs, outputs=outputs)


# 输入形状改为 (12, 72, 64, 3)
input_shape = (input_timesteps, 72, 64, 4)
model = build_multi_step_unet_convlstm(input_shape, output_timesteps)
model.compile(optimizer='adam', loss=physics_informed_loss, metrics=['mae'])

model.summary()
modelfile_name = f'phy_{output_timesteps}h.h5'
# === 5. 训练与验证 ===
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ModelCheckpoint(modelfile_name, save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks
)

# === 6. 评估与可视化 ===
model = load_model(
    modelfile_name,
    custom_objects={'physics_informed_loss': physics_informed_loss}
)
y_pred = model.predict(X_test)  # (N, 6, 72, 64)

# 初始化与 y_pred/y_test 相同形状的空数组用于存放反标准化结果
y_pred_rescaled = np.zeros_like(y_pred)
y_test_rescaled = np.zeros_like(y_test)

# 遍历每个输出通道（3个：Hs, T, WEF）
for channel in range(y_pred.shape[-1]):
    # 对预测结果反标准化
    y_pred_rescaled[..., channel] = output_scalers[channel].inverse_transform(
        y_pred[..., channel].reshape(-1, 1)
    ).reshape(y_pred[..., channel].shape)

    # 对真实结果反标准化
    y_test_rescaled[..., channel] = output_scalers[channel].inverse_transform(
        y_test[..., channel].reshape(-1, 1)
    ).reshape(y_test[..., channel].shape)

# 掩码处理陆地
LAND_THRESHOLD = 0.005
land_mask = np.abs(y_test_rescaled) < LAND_THRESHOLD
y_test_rescaled[land_mask] = np.nan
y_pred_rescaled[land_mask] = np.nan

Hs_pred = y_pred_rescaled[..., 0]
T_pred = y_pred_rescaled[..., 1]
WEF_pred = y_pred_rescaled[..., 2]

Hs_test = y_test_rescaled[..., 0]
T_test = y_test_rescaled[..., 1]
WEF_test = y_test_rescaled[..., 2]

# 计算RMSE和R²
def evaluate(y_true, y_pred):
    rmse = np.sqrt(np.nanmean((y_pred - y_true) ** 2))
    r2 = r2_score(y_true[~np.isnan(y_true)], y_pred[~np.isnan(y_pred)])
    return rmse, r2


hs_rmse, hs_r2 = evaluate(Hs_test, Hs_pred)
print(f"Hs - RMSE: {hs_rmse:.4f},  R²: {hs_r2:.4f}")
t_rmse, t_r2 = evaluate(T_test, T_pred)
print(f"T - RMSE: {t_rmse:.4f},  R²: {t_r2:.4f}")
wef_rmse, wef_r2 = evaluate(WEF_test, WEF_pred)
print(f"WEF - RMSE: {wef_rmse:.4f},  R²: {wef_r2:.4f}")


# 构造保存的数据字典
mat_data = {
    'Hs_pred': Hs_pred,
    'T_pred': T_pred,
    'WEF_pred': WEF_pred,
    'Hs_test': Hs_test,
    'T_test': T_test,
    'WEF_test': WEF_test
}
result_file = f'phy_{output_timesteps}h_result.mat'
# 保存为 mat 文件
sio.savemat(result_file, mat_data)







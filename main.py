import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
from config import Config
from factor import add_technical_factors
from model import StockTransformer
from loss import QuantRegressionLoss
from preprocess import prepare_sequences_fast
from dataset import AugmentedDataset
from train import train_and_save, calculate_factor_ics


warnings.filterwarnings('ignore', category=FutureWarning)
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"🚀 初始化运行环境，计算设备: {device}")
    
    print("正在加载 Parquet 数据集进行时间切片准备...")
    df = pd.read_parquet(Config.DATA_PATH)
    df = df.sort_values(by=['date', 'code']).reset_index(drop=True)
    
    # 构建全局统一的 Stock ID 字典映射 (Label Encoding)
    le = LabelEncoder()
    df['stock_id'] = le.fit_transform(df['code'])
    
    print("🎯 正在构建未来 3 日滚动收益率标签，并执行 [大盘截面中性化]...")
    df['ret_daily'] = df['pctChg'] / 100.0
    df['future_3d_ret'] = df.groupby('code')['ret_daily'].transform(
        lambda x: (x.shift(-1) + 1) * (x.shift(-2) + 1) * (x.shift(-3) + 1) - 1
    )
    df['future_3d_ret'] = df['future_3d_ret'] - df.groupby('date')['future_3d_ret'].transform('mean')
    lower = df['future_3d_ret'].quantile(0.01)
    upper = df['future_3d_ret'].quantile(0.99)
    df['future_3d_ret'] = df['future_3d_ret'].clip(lower, upper)
    print("🔧 正在计算日频选股衍生因子群...")
    df = add_technical_factors(df)

    print("🧠 计算每日跨截面特征归一化 (特征中性化)...")
    # 清理含缺失值的行，确保所有衍生因子都已被考虑进去
    df.dropna(subset=['future_3d_ret'] + Config.RAW_COLS + Config.NEW_FACTOR_COLS + Config.TIME_COLS, inplace=True)
    
    # 将原始列和衍生特征列一并进行截面标准化
    for col in Config.RAW_COLS + Config.NEW_FACTOR_COLS:
        df[f'{col}_cs'] = df.groupby('date')[col].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))

    # ================= 🚀 滚动微调 (Walk-Forward) 时间窗设计 =================
    # 修复了上一步 pandas 版本的 to_period 兼容性问题
    unique_months = pd.PeriodIndex(df['date'].dt.to_period('M').unique()).sort_values()
    
    # 设定：初始使用 48 个月 (4年) 进行 Base 训练。之后每滚动 3 个月 (1个季度) 微调一次。
    base_train_months = 48
    step_months = 3
    
    windows = []
    start_idx = 0
    while start_idx + base_train_months + step_months <= len(unique_months):
        train_period = unique_months[start_idx : start_idx + base_train_months]
        test_period = unique_months[start_idx + base_train_months : start_idx + base_train_months + step_months]
        windows.append((train_period, test_period))
        start_idx += step_months

    print(f"\n🔄 启动 Walk-Forward 滚动回测，共划分出 {len(windows)} 个滚动时间窗")
    
    model = StockTransformer(input_size=Config.INPUT_SIZE, d_model=Config.HIDDEN_SIZE, nhead=4, num_layers=Config.NUM_LAYERS).to(device)
    criterion = QuantRegressionLoss(lambda_ic=2.0, lambda_rank=1.0, margin=0.01).to(device)

    all_test_rank_ics = []

    for idx, (train_period, test_period) in enumerate(windows):
        period_name = f"{train_period[0]}_to_{test_period[-1]}"
        print("\n" + "=" * 60)
        print(f"🌟 正在处理滚动窗口 {idx + 1}/{len(windows)} [{period_name}]")
        print(f"   [Train]: {train_period[0]} ~ {train_period[-1]}")
        print(f"   [Test] : {test_period[0]} ~ {test_period[-1]}")
        
        # 将 Period 转换回 datetime 用于筛选
        train_start, train_end = train_period[0].start_time, train_period[-1].end_time
        test_start, test_end = test_period[0].start_time, test_period[-1].end_time
        
        df_train = df[(df['date'] >= train_start) & (df['date'] <= train_end)].copy()
        df_test = df[(df['date'] >= test_start) & (df['date'] <= test_end)].copy()
        
        # 为了序列生成，测试集前需要拼入过去 Config.SEQ_LENGTH 天的特征作为历史视野
        df_test_historical = df[df['date'] < test_start].tail(len(df['code'].unique()) * Config.SEQ_LENGTH)
        df_test = pd.concat([df_test_historical, df_test]).sort_values(['code', 'date']).reset_index(drop=True)

        print("   -> 正在生成当前窗口的张量序列数据...")
        X_train, rets_train, ids_train, dates_train = prepare_sequences_fast(df_train)
        # np.savez(train_cache, X=X_train, rets=rets_train, ids=ids_train, dates=dates_train)

        X_test, rets_test, ids_test, dates_test = prepare_sequences_fast(df_test)
        # np.savez(test_cache, X=X_test, rets=rets_test, ids=ids_test, dates=dates_test)
        # print("   💾 本地滚动缓存构建完毕。")
            
        train_dataset = AugmentedDataset(torch.from_numpy(X_train).float(), rets_train, stock_ids=ids_train, dates=dates_train, augment=True)
        test_dataset = AugmentedDataset(torch.from_numpy(X_test).float(), rets_test, stock_ids=ids_test, dates=dates_test, augment=False)

        train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, pin_memory=True, num_workers=4)
        
        # 核心逻辑：区分基础训练与微调阶段
        is_finetune = (idx > 0)
        current_lr = Config.LR_FINETUNE if is_finetune else Config.LR_BASE
        current_epochs = Config.EPOCHS_FINETUNE if is_finetune else Config.EPOCHS_BASE
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=current_lr, weight_decay=Config.WEIGHT_DECAY)
        
        best_ic = train_and_save(model, train_loader, test_loader, criterion, optimizer, epochs=current_epochs, is_finetune=is_finetune)
        
        # 🚀 插入：计算并打印单因子 IC
        print(f"\n   📊 因子 IC 诊断分析:")
        factor_ics = calculate_factor_ics(df_test, Config.RAW_COLS + Config.NEW_FACTOR_COLS)
        # 将 IC 排序并打印前 10 个最强因子
        sorted_ics = sorted(factor_ics.items(), key=lambda x: abs(x[1]), reverse=True)
        for name, ic_val in sorted_ics:
            print(f"      {name:20s} : {ic_val:.4f}")

        all_test_rank_ics.append(best_ic)
        print(f"✅ 窗口 {idx + 1} 结束，测试集 (未来一季度) Rank IC 锁定为: {best_ic:.4f}")

    print("\n" + "=" * 60)
    print("🏆 全局 Walk-Forward 滚动回测结束！")
    print(f"总计完成 {len(windows)} 个季度滚动窗口。")
    print(f"全局平均 Rank IC (跨越所有熊牛市): {np.mean(all_test_rank_ics):.4f}")

if __name__ == "__main__":
    main()

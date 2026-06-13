import numpy as np
from numpy.lib.stride_tricks import as_strided
from tqdm import tqdm

def prepare_sequences_fast(df, seq_length=Config.SEQ_LENGTH):
    X_all, ids_all, rets_all, dates_all = [], [], [], []
    
    df_sorted = df.sort_values(['code', 'date']).reset_index(drop=True)
    df_sorted['date_int'] = df_sorted['date'].dt.strftime('%Y%m%d').astype(int)
    
    codes = df_sorted['code'].values
    # 提取 Label Encode 后的股票整数 ID
    stock_ids_array = df_sorted['stock_id'].values 
    features = df_sorted[Config.FEATURE_COLS].values
    future_rets_array = df_sorted['future_3d_ret'].values
    dates_array = df_sorted['date_int'].values
    
    change_idx = np.where(codes[1:] != codes[:-1])[0] + 1
    split_indices = np.concatenate([[0], change_idx, [len(df_sorted)]])
    
    num_stocks = len(split_indices) - 1
    pbar = tqdm(zip(split_indices[:-1], split_indices[1:]), total=num_stocks, desc="  序列窗口极速生成")
    
    for start, end in pbar:
        sub_features = features[start:end]
        sub_future_rets = future_rets_array[start:end]
        sub_dates = dates_array[start:end]
        sub_ids = stock_ids_array[start:end]
        
        n_samples = len(sub_features)
        if n_samples < seq_length + 1:
            continue
            
        shape = (n_samples - seq_length, seq_length, sub_features.shape[1])
        strides = (sub_features.strides[0], sub_features.strides[0], sub_features.strides[1])
        windows = as_strided(sub_features, shape=shape, strides=strides)
        
        means = np.mean(windows, axis=1, keepdims=True)
        stds = np.std(windows, axis=1, keepdims=True) + 1e-4
        scaled_windows = (windows - means) / stds
        scaled_windows = np.clip(scaled_windows, -5.0, 5.0)
        scaled_windows = np.nan_to_num(scaled_windows, nan=0.0, posinf=0.0, neginf=0.0)
        
        tomorrow_rets = sub_future_rets[seq_length:] 
        tomorrow_dates = sub_dates[seq_length:]
        tomorrow_ids = sub_ids[seq_length:]
        
        X_all.append(scaled_windows)
        ids_all.append(tomorrow_ids)
        rets_all.append(tomorrow_rets)  
        dates_all.append(tomorrow_dates)
    
    pbar.close()
    
    X_all = np.concatenate(X_all, axis=0)
    ids_all = np.concatenate(ids_all, axis=0)
    rets_all = np.concatenate(rets_all, axis=0)
    dates_all = np.concatenate(dates_all, axis=0)
    
    return X_all, rets_all, ids_all, dates_all
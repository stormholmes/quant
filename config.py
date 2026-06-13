class Config:
    DATA_PATH = "csi800_full_10y.parquet"
    MODEL_PATH = "best_rolling_model.pth"
    SEQ_LENGTH = 120
    BATCH_SIZE = 1024
    
    # 基础训练与微调超参
    EPOCHS_BASE = 40           # 初始窗口训练轮数
    EPOCHS_FINETUNE = 15       # 滚动微调轮数
    LR_BASE = 0.0003
    LR_FINETUNE = 0.00005      # 微调时学习率降低 10 倍
    WEIGHT_DECAY = 1e-3
    
    MIXUP_PROB = 0.1
    EMA_DECAY = 0.999
    
    # Stock ID Embedding 配置
    NUM_STOCKS = 1000          # 预留足够的股票 ID 空间
    EMBED_DIM = 16             # 股票专属基因特征维度
    
    NEW_FACTOR_COLS = [
        'ret_5d', 'ret_20d', 'ret_60d', 'chg_vol_ratio', 'rsi_14',
        'amplitude', 'hl_ratio', 'close_position',
        'volume_ma_ratio', 'turn_ma_ratio', 'amount_ma_ratio',
        'volume_trend', 'obv_ratio',
        'price_position', 'ma_deviation', 'boll_width',
        'vol_5d', 'atr_14', 'vwap_dev',
        'skew_20d', 'kurt_20d',                 
        'parkinson_vol_20d',                    
        'corr_market_20d'                       
    ]
    
    TIME_COLS = ['sin_dow', 'cos_dow', 'sin_dom', 'cos_dom']
    RAW_COLS = ['close', 'high', 'low', 'volume', 'amount', 'turn', 'pctChg']
    CS_COLS = [f"{col}_cs" for col in RAW_COLS]
    FEATURE_COLS = RAW_COLS + CS_COLS + NEW_FACTOR_COLS + TIME_COLS
    
    INPUT_SIZE = len(FEATURE_COLS)
    HIDDEN_SIZE = 128          
    NUM_LAYERS = 3
import numpy as np
import pandas as pd

def compute_rsi(series, period=14):
    """RSI 计算辅助函数"""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    return 100 - (100 / (1 + (avg_gain / (avg_loss + 1e-8)) + 1e-8))

def add_technical_factors(df):
    """
    计算日频选股衍生因子群，直接修改并返回 df。
    注意：调用前 df 应包含 'code','date','open','high','low','close','volume','turn','amount' 等原始列。
    """
    # 确保按股票、日期排序，便于时序计算
    df = df.sort_values(['code', 'date']).reset_index(drop=True)

    df['ret'] = df.groupby('code')['close'].pct_change()

    # ---- 动量、波动率及复合因子 ----
    df['ret_5d'] = df.groupby('code')['ret'].transform(
        lambda x: x.rolling(5, min_periods=5).apply(lambda r: (1+r).prod()-1).shift(1)
    )
    df['ret_20d'] = df.groupby('code')['ret'].transform(
        lambda x: x.rolling(20, min_periods=20).apply(lambda r: (1+r).prod()-1).shift(1)
    )
    df['vol_20d'] = df.groupby('code')['ret'].transform(
        lambda x: x.rolling(20, min_periods=20).std().shift(1)
    )
    df['chg_vol_ratio'] = (df['ret_5d'] - df['ret_20d']) / (df['vol_20d'] + 1e-8)

    # ---- RSI ----
    df['rsi_14'] = df.groupby('code')['close'].transform(lambda x: compute_rsi(x).shift(1))

    # ---- 日内形态 ----
    df['amplitude'] = (df['high'] - df['low']) / df.groupby('code')['close'].shift(1)
    df['hl_ratio'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-8)

    # ---- 量价相对均线 ----
    df['volume_ma_ratio'] = df.groupby('code')['volume'].transform(
        lambda x: x / (x.rolling(20, min_periods=20).mean().shift(1))
    )
    df['turn_ma_ratio'] = df.groupby('code')['turn'].transform(
        lambda x: x / (x.rolling(20, min_periods=20).mean().shift(1))
    )
    df['amount_ma_ratio'] = df.groupby('code')['amount'].transform(
        lambda x: x / (x.rolling(20, min_periods=20).mean().shift(1))
    )

    # ---- 价格位置与偏离 ----
    low_20 = df.groupby('code')['low'].transform(lambda x: x.rolling(20, min_periods=20).min())
    high_20 = df.groupby('code')['high'].transform(lambda x: x.rolling(20, min_periods=20).max())
    df['price_position'] = (df['close'] - low_20) / (high_20 - low_20 + 1e-8)
    df['ma_deviation'] = df['close'] / df.groupby('code')['close'].transform(
        lambda x: x.rolling(20, min_periods=20).mean()
    ) - 1

    # ---- 更长周期动量与短期波动 ----
    df['ret_60d'] = df.groupby('code')['ret'].transform(
        lambda x: x.rolling(60, min_periods=60).apply(lambda r: (1+r).prod()-1).shift(1)
    )
    df['vol_5d'] = df.groupby('code')['ret'].transform(
        lambda x: x.rolling(5, min_periods=5).std().shift(1)
    )

    # ---- ATR ----
    prev_close = df.groupby('code')['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs()
    ], axis=1).max(axis=1)
    df['atr_14'] = tr.groupby(df['code']).transform(
        lambda x: x.rolling(14, min_periods=14).mean().shift(1)
    )

    # ---- 布林带宽度 ----
    ma_20 = df.groupby('code')['close'].transform(lambda x: x.rolling(20, min_periods=20).mean())
    std_20 = df.groupby('code')['close'].transform(lambda x: x.rolling(20, min_periods=20).std())
    df['boll_width'] = ((ma_20 + 2*std_20) - (ma_20 - 2*std_20)) / ma_20

    # ---- OBV 及比率 ----
    df['obv'] = df.groupby('code', group_keys=False).apply(
        lambda g: (g['volume'] * np.sign(g['close'].diff().fillna(0))).cumsum()
    ).reset_index(drop=True)
    df['obv_ratio'] = df.groupby('code')['obv'].transform(
        lambda x: x / x.rolling(20, min_periods=20).mean().shift(1) - 1
    )

    # ---- VWAP 偏离 ----
    df['avg_price'] = df['amount'] / df['volume']
    df['vwap_dev'] = df.groupby('code')['avg_price'].shift(1)
    df['vwap_dev'] = (df['close'] - df['vwap_dev']) / (df['vwap_dev'] + 1e-8)

    # ---- 收盘位置与成交量趋势 ----
    df['close_position'] = df.groupby('code').apply(
        lambda g: (g['close'] - g['open']) / (g['high'] - g['low'] + 1e-8)
    ).reset_index(level=0, drop=True).shift(1)
    df['volume_trend'] = df.groupby('code')['volume'].transform(
        lambda x: (x.ewm(span=10, adjust=False).mean() - x.ewm(span=30, adjust=False).mean()) /
                  (x.ewm(span=30, adjust=False).mean() + 1e-8)
    ).shift(1)

    # ---- 高阶矩（偏度/峰度） ----
    df['skew_20d'] = df.groupby('code')['ret'].transform(
        lambda x: x.rolling(20, min_periods=15).skew().shift(1)
    )
    df['kurt_20d'] = df.groupby('code')['ret'].transform(
        lambda x: x.rolling(20, min_periods=15).kurt().shift(1)
    )

    # ---- 市场相关性 ----
    df['synth_market_ret'] = df.groupby('date')['ret'].transform('mean')
    df['corr_market_20d'] = df.groupby('code').apply(
        lambda g: g['ret'].rolling(20, min_periods=15).corr(g['synth_market_ret'])
    ).reset_index(level=0, drop=True).shift(1)

    # ---- Parkinson 波动率 ----
    df['hl_log_sq'] = (np.log(df['high'] / df['low'].clip(lower=1e-8))) ** 2
    df['parkinson_vol_20d'] = df.groupby('code')['hl_log_sq'].transform(
        lambda x: np.sqrt(x.rolling(20, min_periods=15).mean() / (4 * np.log(2)))
    ).shift(1)

    # ---- 时间周期特征 ----
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['sin_dow'] = np.sin(2 * np.pi * df['day_of_week'] / 5)
    df['cos_dow'] = np.cos(2 * np.pi * df['day_of_week'] / 5)
    df['sin_dom'] = np.sin(2 * np.pi * df['day_of_month'] / 31)
    df['cos_dom'] = np.cos(2 * np.pi * df['day_of_month'] / 31)

    # 清理中间临时列
    df.drop(columns=['synth_market_ret', 'hl_log_sq', 'day_of_week', 'day_of_month'], inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    return df
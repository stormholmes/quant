import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from torch.optim.lr_scheduler import CosineAnnealingLR
from config import Config
from model import StockTransformer


def evaluate_ic_metrics(eval_model, test_loader, criterion):
    eval_model.eval()
    test_loss = 0
    all_preds, all_trues, all_dates = [], [], []
    
    with torch.no_grad():
        for batch in test_loader:
            b_x = batch[0].to(device)
            b_y_reg = batch[1].to(device)
            b_dates = batch[2].to(device)      
            b_ids = batch[3].to(device).long()
            b_dates_cpu = batch[2].numpy()     
            
            # 传入 stock_ids 给 Embedding 层
            pred_reg = eval_model(b_x, b_dates, b_ids)       
            test_loss += criterion(pred_reg, b_y_reg).item()
            
            all_preds.extend(pred_reg.view(-1).cpu().numpy())
            all_trues.extend(b_y_reg.cpu().numpy())
            all_dates.extend(b_dates_cpu)

    avg_test_loss = test_loss / len(test_loader)
    eval_df = pd.DataFrame({'date': all_dates, 'pred': all_preds, 'true': all_trues})
    
    daily_ic, daily_rank_ic = [], []
    
    for d, group in eval_df.groupby('date'):
        if len(group) < 15: 
            continue
        ic, _ = pearsonr(group['pred'], group['true'])
        rank_ic, _ = spearmanr(group['pred'], group['true'])
        
        if not np.isnan(ic): daily_ic.append(ic)
        if not np.isnan(rank_ic): daily_rank_ic.append(rank_ic)
        
    if len(daily_rank_ic) > 0:
        mean_ic = np.mean(daily_ic)
        mean_rank_ic = np.mean(daily_rank_ic)
        ic_ir = mean_rank_ic / (np.std(daily_rank_ic) + 1e-8)
        ic_win_ratio = np.mean(np.array(daily_rank_ic) > 0)
    else:
        mean_ic, mean_rank_ic, ic_ir, ic_win_ratio = 0.0, 0.0, 0.0, 0.0
        
    return avg_test_loss, mean_ic, mean_rank_ic, ic_ir, ic_win_ratio

def calculate_factor_ics(df_test, feature_cols, target_col='future_3d_ret'):
    """
    计算每个因子在测试集上的 Rank IC
    """
    ic_results = {}
    # 按日期分组，计算每日 IC，最后取均值
    for col in feature_cols:
        daily_ics = []
        for date, group in df_test.groupby('date'):
            # 计算 Rank IC (Spearman)
            ic, _ = spearmanr(group[col], group[target_col], nan_policy='omit')
            daily_ics.append(ic)
        ic_results[col] = np.nanmean(daily_ics)
    return ic_results

def train_and_save(model, train_loader, test_loader, criterion, optimizer, epochs, is_finetune=False):
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    ema_model = None
    if Config.EMA_DECAY > 0:
        ema_model = StockTransformer(
            input_size=Config.INPUT_SIZE, d_model=Config.HIDDEN_SIZE, nhead=4, num_layers=Config.NUM_LAYERS
        ).to(device)
        ema_model.load_state_dict(model.state_dict())
        for param in ema_model.parameters(): param.requires_grad = False

    best_rank_ic = -1.0 
    patience = 8 if is_finetune else 12  # 微调阶段早停容忍度更低
    counter = 0

    for epoch in range(epochs):
        current_epoch = epoch + 1
        model.train()
        train_loss = 0
        
        for batch in train_loader:
            b_x = batch[0].to(device)
            b_y_reg = batch[1].to(device)
            b_dates = batch[2].to(device) 
            b_ids = batch[3].to(device).long()
            
            optimizer.zero_grad()
            pred_reg = model(b_x, b_dates, b_ids)
            loss = criterion(pred_reg, b_y_reg)
            loss.backward()
            
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            if ema_model is not None:
                with torch.no_grad():
                    for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
                        ema_param.data.mul_(Config.EMA_DECAY).add_(model_param.data, alpha=1 - Config.EMA_DECAY)
                    for ema_buffer, model_buffer in zip(ema_model.buffers(), model.buffers()):
                        ema_buffer.copy_(model_buffer)
                        
            train_loss += loss.item()

        scheduler.step()

        eval_model = ema_model if ema_model is not None else model
        avg_train_loss = train_loss / len(train_loader)
        
        avg_test_loss, mean_ic, mean_rank_ic, ic_ir, ic_win_ratio = evaluate_ic_metrics(
            eval_model, test_loader, criterion
        )

        phase_tag = "[微调]" if is_finetune else "[基础]"
        print(f"Epoch {current_epoch} {phase_tag} | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")
        print(f"  📊 Mean IC: {mean_ic:.4f} | Mean Rank IC: {mean_rank_ic:.4f} | IC IR: {ic_ir:.4f} | WinRatio: {ic_win_ratio:.2%}")

        if mean_rank_ic > best_rank_ic:
            best_rank_ic = mean_rank_ic
            torch.save(eval_model.state_dict(), Config.MODEL_PATH)
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"🔥 Early Stopping 触发。")
                break
                
    # 训练完一个窗口后，读取这个窗口表现最好的权重加载回全局模型，供下一个时间窗微调
    model.load_state_dict(torch.load(Config.MODEL_PATH))
    return best_rank_ic

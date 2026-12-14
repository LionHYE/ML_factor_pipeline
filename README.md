# Factor Pipeline

單因子驗證流水線：GP 因子挖掘器丟出一個因子式 → G1–G12 門檻 → 判定三級：

- **PASS**：所有阻斷關卡通過，可單獨交易。
- **COMPONENT**：只在 `standalone_gates`（預設 G8）失敗——訊號真實、樣本外成立，
  但單獨扣成本不夠格，保留作為合成因子的成分。
- **REJECT**：其他阻斷關卡失敗。

每次批次挖掘結束後，`component_pool.py` 把同一實驗（config_hash）的 PASS + COMPONENT
依樣本內平均每日截面 rank 相關去重複（`component_pool.max_corr`，預設 0.7），
輸出 `runs/component_pool_<hash>.json`。排序與相關只用樣本內資料，樣本外留給合成因子驗證。

依賴：`numpy`、`pandas`、`PyYAML`（`pip install -r requirements.txt`）。無其他依賴，Bybit 抓取用標準庫。

## 快速開始

```bash
cd factor_pipeline

# 1) 框架自檢（必做）：有效應要抓到、純噪音要拒絕
python3 sanity_check.py

# 2) 合成資料上測單一因子
python3 run_pipeline.py --expr "reverse(ts_delta(close, 5))" --synthetic --synthetic-effect 0.12

# 3) 真實資料（本地快取優先，缺料才抓 Bybit 並寫回 data_cache/）
python3 run_pipeline.py --expr "rank(ts_std_dev(returns, 20))" --symbols-file symbols_example.txt

# 完全離線（只用本地快取，絕不碰網路）
python3 run_pipeline.py --expr "..." --symbols-file symbols_example.txt --no-refresh

# 4) 跑挖掘器 demo
python3 miner.py
```

## 資料行為

- `data_cache/{SYMBOL}_{tf}.csv` 存在 → 直接讀本地。
- 檔案缺失 → 抓 Bybit v5 kline（linear perp）存回本地。
- 檔案存在但落後兩根 bar 以上且未加 `--no-refresh` → 只補抓缺失段。
- 未收盤的當前 bar 一律丟棄。

## 因子式語法

**無量綱 GP 終端**（生成時只用這些；raw 終端只在手工式子可用）：
`returns, log_ret, body, hl_range, upper_wick, lower_wick, close_pos, rel_dvol, log_dvol, funding, oi_chg`

**原始 OHLCV 終端**（手工式子可用）：
`open, high, low, close, volume, dollar_volume`

運算子命名與語義對齊 [phandas-modify](https://github.com/LionHYE/phandas-modify)，
通過流水線的式子可直接 `from phandas import *` 後使用：

- 元素級：`add subtract multiply divide reverse sign s_log_1p`
- 時序（第二參數為整數視窗，僅允許 3/5/10/20/60）：
  `ts_delay ts_delta ts_mean ts_std_dev ts_sum ts_min ts_max ts_rank ts_zscore ts_av_diff ts_decay_linear`
- 橫截面：`rank zscore`

舊名稱（`neg/sub/mul/div/delay/delta/ts_std/cs_rank/cs_zscore/log`）仍可解析，
會自動轉成 phandas 名稱輸出。

例：`rank(divide(ts_delta(close, 5), ts_std_dev(returns, 20)))`

**正規化**：式子會經過 canonicalize（冪等化簡 rank/zscore/reverse 等），
手工式與挖掘式皆轉成 rank(core(...)) 的正規形式。ConstantExpression
（sign(非負項)、同運算元相減/相除）在 G0_eval 拒絕。

## 門檻（詳見 config.yaml，跑之前鎖死）

| Gate | 檢驗 | 備註 |
|---|---|---|
| G0 | 式子評估/ConstantExpression | 評估失敗 → G0_eval FAIL（阻斷） |
| G1 | 覆蓋率 / 非常數 | coverage >= 0.90 |
| G2 | 未來函數（截斷重算比對） | **挖掘式 SKIP**；逐 bar 完全相等 |
| G3 | 複雜度 | **挖掘式 SKIP**；nodes <= 12, depth <= 4（也是 GP 硬上限） |
| G4 | IS rank IC | \|t\| >= 3（**非阻斷門檻**） |
| G5 | 置換零假設（`g5_null: symbol_permutation`：候選因子本身固定打亂幣種對應 200 次；舊的 `random_expression` 在加密貨幣上會碰到真實的波動/規模效應，不是 null） | 族群誤差率 α=0.05，獨立性 0.1；threshold = max(百分位, σ×Φ⁻¹(1−α/(2m_eff)))；m_eff = breadth×independence |
| G6 | 因子自相關 + 多視窗衰減 | autocorr 用 rank_autocorr；同號 >= 2/3，autocorr >= 0.7 |
| G7 | beta/size/momentum 中性化 | 保留 IC >= 50% 且 \|t\| >= 2 |
| G8 | 成本後 L-S 緩衝回測（`g8_beta_hedge`：以等權宇宙、事前 60 bar 滾動 beta 對沖，對沖調倉也付成本） | Sharpe >= 0.7；進場/出場分位 0.2/0.4；周轉懲罰 0.05 |
| G9 | 視窗 ±30% + 4 regime | 同號且 t 不崩；>= 3/4 regime 同號 |
| G10 | Purged walk-forward OOS | t >= 2 且保留 >= 50% IS |
| G11 | Block bootstrap 95% CI | 下界 > 0（**非阻斷門檻**） |
| G12 | Registry（runs/registry.jsonl） | 必記錄，不論過或不過 |

## 數據處理

- **正點流動性篩選**：point-in-time universe filter（config.yaml `universe:` 段）
  - min_history_bars：最少歷史 bar 數（預設 60）
  - window_bars：流動性檢查窗口（預設 30）
  - min_daily_dollar_volume：最少日均成交額（預設 1M USD）
  
- **加值字段**（config.yaml `extra_fields`）
  - funding：資金費率（per bar）
  - open_interest：持倉量（per bar，自動與 bar 對齊）

- **最終測試集**（holdout）
  - holdout_fraction：保留在測試集、挖掘時不用的比例（預設 0.1）
  - 驗證時自動拆分：前 (1-holdout_fraction) 用於 G1–G11，後段用於 --final-holdout 檢查
  - embargo_bars：IS/OOS 之間的防漏 bar 數（預設 10）

## 誠實規則（比程式碼重要）

1. 門檻跑之前鎖死；事後改門檻 = 整條流水線作廢。
2. 失敗後「微調式子再測」= 新候選，M+1，不是同一個因子的修正。
3. registry 記錄所有嘗試（含失敗）；只記成功 = 刪掉多重檢驗校正。
4. 全過只代表單因子合格；進模型前還要過與現有因子池的相關性關卡。
5. 驗證快取（verify_cache.jsonl）依 signal_key + config_hash + dataset_fingerprint 去重；
   同一因子同一配置同一資料只評估一次（不同 origin 分別評估）。
6. Registry dedupe：M = 唯一測試數，挖掘時剩掉已測試過的 signal_key 再繼續搜尋。

## G8 長短緩衝回測與周轉懲罰

**緩衝機制**（path-dependent buffering）：
- 進場分位：rank >= 1 - entry_q（預設 0.8 = top 20%）
- 出場分位：rank >= 1 - exit_q（預設 0.6 = top 40%）
- 短部位對稱：rank <= entry_q 進，rank <= exit_q 出
- NaN rank → 平倉（position reset）
- 加權：每個多頭 +1/n_long，每個空頭 -1/n_short

**周轉懲罰**（fitness 中）：
- fitness -= g8_search_turnover_penalty × (1 - rank_autocorr)
- 減低短期翻轉、鼓勵持續性信號的挖掘

## 真實資料冒煙測試（本機執行，需網路）

```bash
# 1) 編輯板塊清單（sectors/ 下已附 l1 / defi / meme / ai 四份草稿，自行增刪）
# 2) 驗證並產生可交易清單（自動匹配 1000PEPE / SHIB1000 命名、剔除下架與低流動性）
python3 make_universe.py --sector sectors/l1.txt --min-turnover 1e6

# 包含已下架幣種（減低倖存者偏誤，但 Bybit 可能無法回溯全歷史）
python3 make_universe.py --sector sectors/l1.txt --min-turnover 1e6 --include-delisted

# 3) 冒煙：經典因子各跑一次，確認抓料/快取/G1–G12 在真實資料上正常
python3 run_pipeline.py --expr "reverse(rank(ts_sum(returns, 5)))" --symbols-file symbols_l1.txt
python3 run_pipeline.py --expr "rank(ts_std_dev(returns, 20))" --symbols-file symbols_l1.txt

# 4) 正式挖礦：只用 IS 段挖掘，top-20 逐支跑完整 G1–G12
#    驗證階段使用 --no-refresh 固定同一份資料快取
python3 miner.py --symbols-file symbols_l1.txt --no-refresh

# 只產出 top-20、不逐支驗證
python3 miner.py --symbols-file symbols_l1.txt --no-refresh --no-verify
```

真實資料挖掘會將 top 候選保存到 `runs/miner_*.json`，並把每支候選的完整驗證報告與 registry 記錄到 `runs/`。

判讀原則：冒煙測試的重點是流程跑通，不是找 Alpha；經典因子大多 REJECT 是正常現象。
若 G1 失敗，先查幣種上市時間是否太短（歷史不足 750 bar 會被警告）。

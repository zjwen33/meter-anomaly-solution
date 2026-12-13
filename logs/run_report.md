# 執行報告（run_all.py 自動產生）

## 硬體規格
| 項目 | 規格 |
|---|---|
| 機型 | — |
| 晶片／CPU | Intel(R) Xeon(R) CPU @ 2.00GHz（x86_64），2 核心 |
| RAM | 13 GB |
| GPU | 未使用（純 CPU） |

## 軟體規格
| 項目 | 版本 |
|---|---|
| OS | Ubuntu 24.04.5 LTS，x86_64 |
| Python | 3.13.18（uv 0.13.15 建立的虛擬環境） |
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1（HistGradientBoostingClassifier、ExtraTreesClassifier） |
| joblib／threadpoolctl | 1.6.0／3.7.0 |
| OpenMP／BLAS | libgomp（scikit-learn 內附），1 執行緒／scipy-openblas |

## 各步驟時間
| 步驟 | 內容 | 時間 | 記憶體峰值 |
|---|---|---|---|
| 前處理 | convert → grid → features ×3 → rules | 3.9 分 | 7.9 GB |
| HGB base | 5 折 CV ＋ 測試集預測 | 74.1 分 ＋ 34.5 分 | 6.3 GB |
| HGB v2 | 5 折 CV ＋ 測試集預測 | 91.3 分 ＋ 39.1 分 | 7.7 GB |
| HGB v2b | 5 折 CV ＋ 測試集預測 | 82.3 分 ＋ 36.5 分 | 7.0 GB |
| HGB v3 | 5 折 CV ＋ 測試集預測 | 86.2 分 ＋ 37.7 分 | 7.3 GB |
| ExtraTrees | 5 折 CV ＋ 測試集預測、機率裁切 | 43.4 分 | 6.4 GB |
| 最終組裝 | 融合＋後處理 → 對沖檔 → 與上傳檔比對 | 0.5 分 | 1.6 GB |
| 合計 |  | 8 小時 49 分 |  |

## 重現驗證
| 檢查 | 結果 |
|---|---|
| 重現的 `submission_v12_et_blend.csv` 與上傳檔逐列比對 | 3,999,646 列中 0 列不同；陽性 253,715／253,715；CSV 內容逐位元組相同 |
| 重現的 `submission_v12_et_blend_hedge842normal.csv` 與上傳檔逐列比對 | 3,999,646 列中 0 列不同；陽性 248,289／248,289；CSV 內容逐位元組相同 |
| OOF F1（依建築分組 5 折、門檻 0.5，`make_final.py` 輸出） | 0.96624（提交時為 0.96624） |
| 執行日期與機器 | 2026-12-12，—（Intel(R) Xeon(R) CPU @ 2.00GHz，13 GB），Ubuntu 24.04.5 LTS |

兩個提交檔都與上傳到 Kaggle 的檔案完全相同。

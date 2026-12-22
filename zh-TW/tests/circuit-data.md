---
title: "電路輸入（Circuit inputs）與元件（Components）"
lang: zh-TW
sidebar: testing-zh-tw
---


這些測試從明確輸入資料與電路宣告開始，檢查 SCNSim 是否保留導體順序與來源身分，以及小型元件網路是否依宣告支路組裝。

## RLGC／Q2D 案例使用什麼資料

Ansys Q2D 是準靜態二維截面擷取工具（quasi-static two-dimensional cross-section extraction），可輸出分佈傳輸線的每單位長度參數。本測試只用合成逗號分隔值檔（CSV）檢查檔案格式與導體對應，不讀取電腦輔助設計（CAD）版圖，也不執行電磁求解器。5 GHz 是擷取頻率中繼資料，不是頻率掃描結果。

檔案依序命名兩條訊號導體 `trace_a`、`trace_b`，並一對一映射至 `readout`、`filter`；`ground` 是接地參考導體（reference conductor），未列入兩條訊號的矩陣列與欄。每單位長度電阻（resistance）、電感（inductance）、電導（conductance）與電容（capacitance）的首字母合稱 RLGC 參數：電阻 `R` 表示串聯導體損耗（Ω/m），電感 `L` 表示自感與互感的磁能儲存（H/m），電導 `G` 表示並聯漏電（S/m），電容 `C` 表示節點電場儲存（F/m）：

```text
R = [[0.18,  0.00], [ 0.00, 0.22]] ohm/m
L = [[420,   75 ], [ 75, 395 ]] nH/m
G = [[0,      0 ], [  0,   0  ]] S/m
C = [[175,  -22 ], [-22, 168 ]] pF/m
```

`C` 的負非對角元素依矩陣慣例表示耦合（coupling），不代表存在負值實體電容。案例沒有線長、導體寬度、間隙、厚度、基板或介電層堆疊，因此無法決定唯一實體幾何；這些數值只說明載入器契約，不是實際截面擷取結果。

![合成 Q2D CSV 的兩個訊號導體、ground 參考與四個每單位長度矩陣；線條是拓撲示意，沒有 CAD 尺寸。](figures/rlgc-inputs.svg){#fig-rlgc-inputs}

{{< askr-image-view target="fig-rlgc-inputs" mode="inline" >}}

[開啟互動式 Plotly 圖](figures/rlgc-inputs.html)。

## 載入器如何檢查資料

1. 建立 `RLGC` 物件，再檢查有序訊號名稱、參考導體與四個矩陣。嘗試修改回傳陣列及指派屬性；數值必須保持不變，屬性指派必須遭拒。
2. 載入合成 CSV，檢查內容摘要與一對一有序對應。修改 mapping 或檔案內容，確認不完整對應、標頭變更與無效文字都會明確失敗。
3. 提供無效係數與重複導體名稱。測試會以 `SCNSimValidationError` 拒絕非對稱電阻矩陣、非正定電感或電容矩陣、正非對角電導，以及重複名稱。這些是 RLGC 係數檢查，不是另一個已組裝導納矩陣的檢查。來源：[test_rlgc.py](https://github.com/NCUPHY-LTLab/scnsim/blob/codex/r2-jax-only-surface/tests/test_rlgc.py)。

## 元件網路如何組裝

元件工廠（component factory）案例依型錄宣告兩個對稱超導量子干涉元件（superconducting quantum interference device，SQUID），並聯接地。每個約瑟夫森接面（Josephson junction）為 8 nH、2 fF，兩個迴路分別為 4 nH、9 nH，電感耦合（inductive coupling）係數為 0.25，模型另含 50 Ω 端口。

1. 從宣告元件展開後的各支路入射關係（branch incidences），獨立組裝三乘三剛度矩陣 `K`，並使用 `M = k sqrt(La Lb)`。
2. 依測試指定的數值條件界限，將獨立矩陣與編譯出的元件矩陣戳記（matrix stamp）比較。
3. 將互感圖替換為三個 1 nH 電感，兩兩耦合係數為 0.9、0.9、-0.9。完整電感矩陣不是正定矩陣，因此元件宣告必須引發 `SCNSimError`。

這些元件工廠與支路展開測試不會執行非線性或諧波平衡模擬。來源：[test_component_models.py](https://github.com/NCUPHY-LTLab/scnsim/blob/codex/r2-jax-only-surface/tests/test_component_models.py)。

## 如何檢驗輸入包

[輸入包](../docs/guides/input-packages.qmd)是一個 JSON 檔案，裡面有一個電路和要求解的頻率。三個公開範例分別是：參考阻抗不同的兩埠電路、含互感且埠不照字母排列的三埠電橋，以及無損傳輸線。

1. 求解每個範例，並把 S 的每個複數元素與獨立的 NumPy 計算比較。該計算讀取同一份 JSON，不匯入 SCNSim。兩個集總電路的差異不得超過 1e-10；以 200 段求解的傳輸線，與精確傳輸線的差異不得超過 1e-4。
2. 在獨立計算中故意弄錯：埠對調、互感正負相反、阻抗錯誤，或相位慣例相反。每一種都必須讓 S 改變超過 0.1，這樣範例才抓得到。
3. 針對每個問題代碼，把一份合格的輸入包改一小處。`check_input_package` 必須只以那一個問題拒絕它，而且位置與名稱都正確。
4. 檢查懷有惡意的檔案：極深的巢狀、極大的數字、特殊字元與很長的名稱。每次拒絕都必須是可寫成 JSON 的純資料，而且每個問題最多 3,000 位元組。
5. 把名稱寫成程式碼、路徑、位址與格式字串，並在檢查與求解期間監看 Python 的每一個檔案、行程、匯入與網路事件。名稱不得出現在這些事件裡，過程中也不得寫入檔案或開啟連線。

6. 計算範例的 `input_id`，並在每個平台與固定的值比較。改變任何數值、節點、順序或頻率都必須改變它，重新排版則不得改變它。
7. 檢查之後把檔案換掉，求解的仍必須是檢查過的內容。`input_id` 與預期不同的檔案必須被拒絕。
8. 用 `run.write_input_package()` 寫出電路、求解檔案，再把 S 的每個複數元素與同一個 `CircuitRun` 的 `run.solve()` 比較，差異不得超過 1e-10。電路有三個：子系統裡的浮接對稱 SQUID，與一個從接地端開始的電感之間有正負兩種互感；段數隨長度決定的兩條耦合導體；以及教學第 1 章的電路。每個電路都使用不同於基準值的參數點。檔案還原之後再寫一次，`input_id` 必須不變。
9. 要求寫出格式裝不下的每一種內容。拒絕時必須指名所有原因；被拒絕或中途失敗時，不得留下檔案。

來源：[test_input_package.py](https://github.com/NCUPHY-LTLab/scnsim/blob/develop/tests/test_input_package.py)、[test_write_input_package.py](https://github.com/NCUPHY-LTLab/scnsim/blob/develop/tests/test_write_input_package.py)。

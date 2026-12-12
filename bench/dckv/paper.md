# 原文與 Qwen3-8B 移植

原文在 Qwen3.5-2B 的六個 full-attention 層壓縮 K/V，其餘層的 recurrent state 固定保留。論文的 55×／100× 是壓縮區域的每 token 儲存比例；報告的是 benchmark **絕對分數差**。論文保留首 4、末 128 個位置並單列 codec 權重。這和本賽將所有位置、metadata 及 torch.save 開銷計入 payload、再以同題 BF16 總分計算相對 Performance，是兩套不同的分母。[原文 §1、§3、§4、附錄 C](https://arxiv.org/pdf/2610.36950)

原編碼器將六層 pre-RoPE K 和 V 組成 6,144 維向量，以聯合 PCA 初始化 2,048 維變換。編解碼各有零輸出起始的非線性支路，各分量學習自己的步長。靜態模型把量化格間的 Laplace 機率交給 rANS；條件版本先編偶數位置，再以已解碼鄰居及原始 token embedding 預測奇數位置。論文的消融把同一表示改用不同熵模型，也測過只有線性變換的版本，顯示表示學習和無損縮碼各自都有可量測的貢獻。[原文 §3、表 2、表 5–6](https://arxiv.org/pdf/2610.36950)

作者用獨立 web 與數學文件初始化 PCA，再於教育文本上，以 frozen teacher 的續文 KL 和碼長聯合訓練。主要訓練使用兩張 A100、約十億 tokens；附錄列出 4,096-token 前綴、256-token 續文、可微量化和各類參數不同的 learning rate。公開可查的是作者引用的熵編碼器；本次檢索論文、程式連結及 GitHub 未找到作者發布的完整 DCKV 原始碼或 checkpoint。本專案為獨立實作。[原文 §3.5、附錄 A–C](https://arxiv.org/pdf/2610.36950) · [論文使用的 torch-ans](https://github.com/worldlife123/torch_ans)

Qwen3-8B 有 36 層、每層 8 個 KV heads、head dim 128，每 token 原始 K/V 共 73,728 個 BF16 數。若保留 2,048 維全域 latent，光是兩個 FP16 稠密矩陣就需 576 MiB，超過本賽 100 MiB。pilot 改成同一 head 相鄰兩層的 K/V 共 512 維，並用每層每 head 分開編 K 與 V 對照。所有候選都保留完整 token 序列。每個群組用獨立分析與合成矩陣，decoder 另有 8 維 GELU 殘差；FP16 checkpoint 在解碼時提升為 FP32 運算。

為控制成本，pilot 用固定有號 4-bit 格與逐分量步長、按分量排列、可逆的標準函式庫 DEFLATE 與原始資料回退。QAT 用 STE；短程蒸餾以凍結模型的輸出 KL 為主，加入正規化重建與依量化值估計的靜態碼率。此碼率是 surrogate，實際排名使用檔案 bytes。競賽解碼器只讀 payload 及 codec 資產；旋轉位置可由完整序列長度推得。原文的 token embedding、免費 token IDs 與同程序編解碼假設都不適用於此實作。查詢只在獨立 decoder 的外部評測器生成答案時送入。

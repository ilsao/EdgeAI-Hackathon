# DCKV standalone pilot

[研究決策與數字](results/decision.md) · [完整逐配置結果](results/pilot.md) · [原文與移植差異](paper.md) · [事前預算與門檻](protocol.md) · [凍結題號](pilot-ids.json) · [Slurm 作業](jobs.json)

## 資料和模型

使用專案既有 Qwen3-8B BF16 環境與原版 LongBench-v1。PCA 直接取用先前 96 篇自建校準文章的 pre-RoPE K 和 V，各選 32 個對齊位置。原始來源與重建命令在 [highrate 研究說明](../highrate/RESEARCH.md)。訓練使用新 seed 產生 24 篇獨立的多語、程式碼與檔案紀錄格式合成文章，context 長度輪流為 384、768、1024、1536，接下來 16 tokens 作 frozen LM 蒸餾。三個不同 seed 與長度的獨立合成文件追蹤 output KL。各文章的 token SHA-256 存在原始 training.json。真實 stdlib 文件亦用於有限的寬 latent 碼率診斷。

J192、J128、J84、J64、J42 代表相鄰兩層同一 KV head 的 K/V 拼為 512 維後的 latent 寬度。S16 是每層每 head 分開對 128 維 K 或 V 做 rank-16 變換，因此和 J64 的每 token 符號數相同。每個群組各有自己的中心與通道塊尺度。Uniform 是每組共用量化步長的 PCA，PCA 依主成分校準步長；QAT 由此進行 64 次重建更新。KL16、KL64 是再做 16 或 64 次 teacher–student 更新的 checkpoint。兩個模型前向使用相同 frozen Qwen，只讓 codec 接受梯度。覆蓋全部 36 層、全部 heads 和序列位置。

評測以 [split.py](split.py) 依任務、長度及 ID 選擇 24 題。B、C 各十二題，各有中英文檢索共四題，並含多跳問答、摘要及程式。B、C 為本次 DCKV 訓練留出，曾在先前研究用於量測其他方法。資料準備程序產生只有前綴的檔案，producer 只讀前綴，逐題存完同一分片的全部 payload 後退出。新的 Python 程序用空模型／tokenizer 參照建立 codec 並還原，評測器再送入依原始 position IDs 的問題與生成後綴。每個任務沿用完整原版生成上限，greedy、enable_thinking=False。每片第一題另跑完整未壓縮 baseline，驗證既有答案文字一致。其餘題目依相同 ID、長度與 BF16 bytes 配對重用官方模板的歷史本地對照。實作的 30 GiB 限制是 H200 的 PyTorch allocator 配額。

## 重現

在專案根目錄執行。以 KV_WORK 指定已準備的專案資料（預設 /work/$USER/edgeai-kv）。先用 sinfo -a 確認 h200_256gpu；以下以同步等待各階段為例，完整實驗曾用 aftercorr 讓獨立分片銜接。每次訓練、GPU 測試及模型推論一律用 Slurm。共用主機時控制實際 GPU 用量。

1. 生成凍結清單，執行 `python bench/dckv/split.py`。
2. 提交 `sbatch --array=0-5%6 bench/dckv/job.sbatch train`。程式將五個階段的 FP16 codec checkpoint 存至 `$KV_WORK/dckv_pilot/<arm>/<step>/assets.pt`，同目錄有獨立 compress.py。可重現矩陣與量化器的訓練程式為 [train.py](train.py)，該檔保存所有超參數。checkpoint 只含 codec，訓練歷程保存在每個 arm 的 training.json。
3. 用專案 Python 執行 `bench/dckv/tensor_wire.py` 生成相同權重、以 uint8 tensor 存壓縮位元組的版本。在 `$KV_WORK/dckv_pilot/tensor/<arm>/<step>/` 取該版本完整一對檔案。舊版保留 Python bytes 封裝。
4. 先提交 `sbatch --array=0-7%8 --time=00:30:00 bench/dckv/job.sbatch eval`，再以 `sbatch --array=0-7%8 --time=00:16:00 --export=ALL,DCKV_WIRE=tensor bench/dckv/job.sbatch eval` 測修正封裝。每輪共 15 組配置，實際獨立存讀與完整生成。分片與暫存狀態在 `$KV_WORK/dckv_pilot/eval/<job>/`。訓練、診斷與評估的標準輸出為 `logs/slurm/slurm-<job>_<shard>.out`。
5. 獨立診斷 `sbatch --time=00:06:00 bench/dckv/job.sbatch floor`。它在兩篇獨立上下文，以相同已訓練矩陣調整量化步長的下限，逐候選存成真正的 torch.save 並量 teacher KL。規則與允許的追加實驗寫在 protocol.md。若 floors.json 記錄通過的 winner，使用同一份凍結清單執行 `sbatch --array=0-7%4 --time=00:08:00 --export=ALL,DCKV_WIRE=tensor,DCKV_ARMS=wide/floor bench/dckv/job.sbatch eval` 驗證該一組。
6. 以實際新 Job ID 更新 jobs.json，包括獨立重跑的分片。用含 NumPy 和 Matplotlib 的 Python 執行 `bench/dckv/report.py`，讀取兩批完整結果與 Slurm accounting，輸出 CSV、圖、彙總和 checkpoint 雜湊。

最初評測的第 5 片在 009 節點執行超過八分鐘仍未完成首篇編碼，當時尚無該片的品質分數。它被撤下並在其他 H200 以相同配置完整重跑。兩輪的有效第 5 片分別是 1014397 與 1014398；耗費的原作業時間也計入總預算。

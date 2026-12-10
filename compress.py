class KVCompressor:
    query_window = 64          # 選擇性：compress() 收到的 query 數量；<= 0 表示全部 prompt token

    def __init__(self, model, tokenizer):
        """模型載入後呼叫一次。model 為 transformers 的 Qwen3ForCausalLM (bf16, cuda)。
        若有附 assets.pt，請在這裡讀取：
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt")
            self.params = torch.load(path, map_location="cuda")
        """

    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):   # 選擇性
        """
        若有定義，prefill 時每一層 attention 算完後會呼叫一次（layer_idx = 0..35）：
          hidden_states [1, seq_len, 4096]       該層 attention 的輸入（已過 input layernorm）
          queries       [1, 32, seq_len, 128]    該層全部 token 的 query（已套 RoPE）
          keys, values  [1, 8, seq_len, 128]     該層的 K / V
        用來累積完整 attention 統計等資訊（例如 H2O），不必自己重跑 prefill。
        傳入的都是複本，修改它們不會影響模型。
        """

    def compress(self, kv, queries, info):
        """
        kv      : 長度 36（每層一個）的 list，元素為 (key, value)
                  key/value shape [1, 8, seq_len, 128]，dtype bfloat16，位於 cuda；key 已套用 RoPE。
        queries : 長度 36 的 list，元素 shape [1, 32, W, 128] (bf16)：
                  prompt 最後 W = min(query_window, seq_len) 個 token 套用 RoPE 後的 query states，
                  可用來估計 token 重要度（如 SnapKV）。
        info    : dict，包含 input_ids [1, seq_len]、context_length (int)、query_window (int)
        return  : 存放壓縮表示的 Python 物件（tensor、list / dict / tuple、數值、bytes、
                  compress.py 中定義的 class ...），必須能用 torch.save 序列化
                  （不可包含 lambda、檔案、模型或 self 本身）
        """

    def decompress(self, compressed):
        """
        接收 compress() 回傳物件經序列化、再還原後的複本（tensor 會在原本的裝置上，例如 cuda），
        必須回傳長度 36 的 list，每層一個元素：
            (key, value)          或
            (key, value, mask)
        - key / value：shape [1, 8, L, 128]，dtype 會自動轉為 bfloat16
        - 每層的 L 可以不同（例如 PyramidKV），但須 1 ≤ L ≤ seq_len
        - mask（選擇性）：bool tensor [1, 8, L]，True 表示該 head 可以看到這個位置。
          讓每個 head 保留不同數量的 token（例如 Ada-KV）：各 head 補齊到同一長度 L，
          補上的位置設為 False。
        之後生成的 token 會接在每層的 L 個位置之後（新生成的 token 不壓縮、所有 head 都看得到），
        位置編碼沿用原本的位置繼續往下編號。
        注意：decompress() 中不得執行模型或使用模型權重運算（見第 5 節規則）。
        """

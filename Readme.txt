# Local Qwen3-8B OpenAI-Compatible Server

## 1) Install & Run
```powershell
# (1) Conda
conda activate qwen8b

# (2) (Optional) Auth: require this exact key in Authorization: Bearer <key>
$env:OPENAI_API_KEY = "testkey123"

# (3) Start server
python C:\Ai\coding_Ai\server_local.py `
  --base Qwen/Qwen3-8B `
  --adapter C:\Ai\coding_Ai\out\qwen3_8b_qlora_full `
  --host 127.0.0.1 --port 8000

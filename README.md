# Survev AI RL V3 (`survev_AI_RL` — RL Commander V3 + Behavior Cloning + WebSocket)

Bộ não AI bot Survev kiến trúc **RL Commander V3** (kết hợp **Behavior Cloning Warm-Start** + **Hybrid Masked PPO**) chạy qua giao thức nhị phân WebSocket RFC 6455 (**0 dependency ngoài** khi inference bằng Node.js), huấn luyện trực tiếp với **PyTorch GPU/CPU** và **Live Web Dashboard** từ `AI_training`.

---

## 1. Hướng dẫn cài đặt & sử dụng tổng (Linux / macOS & Windows)

### Yêu cầu hệ thống

- **Git**
- **Node.js >= 18** (khuyên dùng **v22 LTS**)
- **Python >= 3.10** (để chạy launcher, trainer PyTorch và Web Dashboard)

### Cấu trúc thư mục chuẩn

Để train RL trong môi trường game Survev thật (đủ map, vật phẩm, vòng bo, tòa nhà), bạn nên tải thêm **mã nguồn Sàn đấu Survev** (`tailored-survev-sourcecode`, trước đây là `survev-master`) cùng **3 repository AI** đặt chung một thư mục cha (ví dụ `survev-workspace/`):

```text
survev-workspace/
├── tailored-survev-sourcecode/ # Sàn đấu Survev (Live Spectate + Bản đồ + Hub AI Telemetry)
├── AI_training/                # Web Studio (Sơ đồ cây 2 nửa màn hình) + Trainer + Dashboard
├── survev_AI_NORL/             # Bot cổ điển (rule-based) làm giáo viên BC, đối thủ chuẩn & baseline
└── survev_AI_RL/               # Bot này (RL Commander V3 + Browser Bundle + weights + metrics)
```

> - **Lưu ý:** nếu chỉ muốn test nhanh offline bằng `--mock`, bạn không bắt buộc phải tải `tailored-survev-sourcecode`, nhưng Mock Server chỉ là môi trường giả lập đơn giản — muốn train RL đạt chất lượng thật, hãy bật `tailored-survev-sourcecode` (hoặc trỏ `--url` tới một Survev server đang chạy sẵn / `survev.io` qua Chrome/Headless).
> - Nếu đặt các thư mục ở vị trí khác, có thể truyền cờ `--ai-dir` / `--rl-ai-dir` hoặc đặt biến môi trường `SURVEV_AI_NORL_DIR`, `SURVEV_AI_RL_DIR`, `NODE_BIN`.

### Bước 1 — Cài đặt môi trường

#### Linux / macOS (Bash)

```bash
mkdir -p survev-workspace && cd survev-workspace
git clone https://github.com/ThanhtunggS/AI_training.git
git clone https://github.com/ThanhtunggS/AI_brain.git survev_AI_NORL
git clone https://github.com/ThanhtunggS/survev_AI_RL.git survev_AI_RL

cd AI_training
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
# Tùy chọn nhẹ hơn nếu máy không có GPU NVIDIA:
# .venv/bin/pip install numpy && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

#### Windows (PowerShell hoặc CMD)

```powershell
mkdir survev-workspace
cd survev-workspace
git clone https://github.com/ThanhtunggS/AI_training.git
git clone https://github.com/ThanhtunggS/AI_brain.git survev_AI_NORL
git clone https://github.com/ThanhtunggS/survev_AI_RL.git survev_AI_RL

cd AI_training
python -m venv .venv
.venv\Scripts\pip install --upgrade pip
# Bản chuẩn (tự kèm CUDA nếu có hoặc CPU):
.venv\Scripts\pip install -r requirements.txt
# Hoặc chỉ cài PyTorch CPU cho nhẹ dung lượng:
# .venv\Scripts\pip install numpy
# .venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Bước 2 — Kiểm tra hệ thống trước khi train

**Linux / macOS:**
```bash
../survev_AI_NORL/run.sh --self-test
../survev_AI_RL/run.sh --self-test
.venv/bin/python rl_trainer.py --self-test
```

**Windows:**
```bat
..\survev_AI_NORL\run.bat --self-test
..\survev_AI_RL\run.bat --self-test
.venv\Scripts\python rl_trainer.py --self-test
```

### Bước 3 — Các chế độ chạy & huấn luyện

#### Cách 1: Menu tương tác (dễ nhất cho người mới)

- **Linux / macOS:** `cd AI_training && ./run.sh`
- **Windows:** `cd AI_training && run.bat` (hoặc nhấp đúp `run.bat`)

#### Cách 2: Train offline nhanh với Mock Server (`--mock`, không cần Survev server ngoài)

- **Linux / macOS:**
  ```bash
  cd AI_training
  python3 launch_bots.py --ws-bot --mock --normal-count 4 --rl-count 4 --rl-train
  ```
- **Windows:**
  ```bat
  cd AI_training
  run.bat --ws-bot --mock --normal-count 4 --rl-count 4 --rl-train
  ```

#### Cách 3: Train trên Local Survev Server (`http://127.0.0.1:8000`, `region=local`)

Khuyến nghị bật Local Survev Server từ mã nguồn `tailored-survev-sourcecode` trước (chạy `./start_local_server.sh` trên cổng `8000`/`8001`/`3000`). Quy trình chuẩn cho **RL Commander V3** gồm **2 bước** (Bước 3A chỉ cần chạy **1 lần duy nhất** nếu train mới từ đầu):

##### Bước 3A — Warm-start bằng Behavior Cloning (chỉ chạy 1 lần khi train từ `v0`)

> **Lưu ý:** Nếu bạn dùng sẵn `models/policy_weights.json` V3 (`schemaVersion: 3`) đã được train mồi từ repo, bạn có thể **bỏ qua Bước 3A** và chạy thẳng **Bước 3B**.

1. **Ghi dữ liệu mẫu từ giáo viên NORL** (`--rl-bc-record` -> `models/bc_demos.jsonl`, khuyến nghị **>= 20,000 mẫu**, bật `--modes 0,2` để học cả Solo + Squad; khi đủ mẫu trên màn hình, nhấn `Ctrl + C` để dừng):
   - **Linux / macOS:**
     ```bash
     cd AI_training
     python3 launch_bots.py --ws-bot --url http://127.0.0.1:8000 --region local --modes 0,2 --normal-count 0 --rl-count 80 --bots-per-worker 40 --rl-bc-record
     ```
   - **Windows:**
     ```bat
     cd AI_training
     run.bat --ws-bot --url http://127.0.0.1:8000 --region local --modes 0,2 --normal-count 0 --rl-count 80 --bots-per-worker 40 --rl-bc-record
     ```
2. **Train mồi có giám sát thành `policy_weights.json`** (`--rl-bc-train --rl-bc-epochs 20`, dùng `--rl-device cuda` nếu có GPU NVIDIA hoặc `cpu`):
   - **Linux / macOS:**
     ```bash
     cd AI_training
     python3 launch_bots.py --ws-bot --normal-count 0 --rl-count 1 --rl-bc-train --rl-bc-epochs 20 --rl-device cuda
     # Hoặc gọi trực tiếp trainer:
     # .venv/bin/python rl_trainer.py --train-bc --bc-epochs 20 --device cuda
     ```
   - **Windows:**
     ```bat
     cd AI_training
     run.bat --ws-bot --normal-count 0 --rl-count 1 --rl-bc-train --rl-bc-epochs 20 --rl-device cuda
     REM Hoặc: .venv\Scripts\python rl_trainer.py --train-bc --bc-epochs 20 --device cuda
     ```

##### Bước 3B — Train PPO V3 trực tiếp để RL tự tiến hóa

Thả hỗn hợp Bot Thường (`NORL`) + Bot `RL` trên Solo hoặc xen kẽ Solo + Squad (`--modes 0,2`), tự chia worker (`--bots-per-worker 40`, tối đa **240 bot**):

- **Linux / macOS:**
  ```bash
  cd AI_training
  # Cấu hình gọn (6 Thường + 6 RL, Solo):
  python3 launch_bots.py --ws-bot --url http://127.0.0.1:8000 --region local --mode 0 --normal-count 6 --rl-count 6 --rl-train --rl-device cuda
  # Quy mô lớn 160 bot (80 Thường + 80 RL, Solo + Squad, CUDA):
  python3 launch_bots.py --ws-bot --url http://127.0.0.1:8000 --region local --modes 0,2 --normal-count 80 --rl-count 80 --bots-per-worker 40 --rl-train --rl-device cuda
  ```
- **Windows:**
  ```bat
  cd AI_training
  run.bat --ws-bot --url http://127.0.0.1:8000 --region local --mode 0 --normal-count 6 --rl-count 6 --rl-train --rl-device cuda
  run.bat --ws-bot --url http://127.0.0.1:8000 --region local --modes 0,2 --normal-count 80 --rl-count 80 --bots-per-worker 40 --rl-train --rl-device cuda
  ```

> **Train phân tán nhiều Terminal / nhiều máy LAN:** mở máy chính với `--rl-trainer-host 0.0.0.0 --rl-trainer-port 8765`, rồi ở terminal/máy phụ truyền thêm `--rl-trainer-url http://<IP_MAY_CHINH>:8765` (hoặc `http://127.0.0.1:8765` nếu cùng máy).

#### Cách 4: Chạy thi đấu / inference không train (giữ nguyên trọng số hiện tại)

- Qua `AI_training` (chỉ cần **bỏ cờ `--rl-train`**):
  ```bash
  # Linux / macOS:
  python3 launch_bots.py --ws-bot --url http://127.0.0.1:8000 --region local --mode 0 --normal-count 4 --rl-count 4
  ```
  ```bat
  REM Windows:
  run.bat --ws-bot --url http://127.0.0.1:8000 --region local --mode 0 --normal-count 4 --rl-count 4
  ```
- Hoặc chạy độc lập ngay trong `survev_AI_RL`:
  ```bash
  # Linux / macOS: ./run.sh | Windows: run.bat
  ./run.sh --api http://127.0.0.1:8000 --region local --mode 0 --count 4 --name BotRL
  ```

### Theo dõi, tiếp tục train & lưu trọng số an toàn

- **Live Web Dashboard:** khi chạy qua `AI_training`, mở trình duyệt tại `http://127.0.0.1:8766` để xem Win Rate, Kills, Damage, Reward, Policy Loss/Entropy, **RL Commander V3 Telemetry** (`MOVE / LOOT / BREAK / EXIT / TEAM`, `HEAL`: `AUTO / HEAL / NO_HEAL`, vector `World XY`, `BC Demos`) và bảng đối đầu **NORL vs RL** trực tiếp.
- **Tiếp tục train (Resume) & Checkpoints:** mặc định `rl_trainer.py` tự nạp `survev_AI_RL/models/policy_weights.json`, ghi nối tiếp vào `models/training_metrics.csv` và lưu checkpoint định kỳ vào `models/checkpoints/` (đã ignore khỏi Git cùng `models/bc_demos.jsonl`).
- **Train lại từ con số 0 (Reset):**
  - Linux / macOS: truyền `--rl-fresh` vào `launch_bots.py` hoặc chạy `.venv/bin/python rl_trainer.py --fresh`.
  - Windows: truyền `--rl-fresh` vào `run.bat` hoặc chạy `.venv\Scripts\python rl_trainer.py --fresh`.
- **Dừng train an toàn:** nhấn **`Ctrl + C`** một lần trong terminal để trainer lưu bản weights mới nhất trước khi thoát.

### Biến môi trường & cờ tùy chọn

| Biến / Cờ | Công dụng |
|---|---|
| `--modes 0,2` / `all` | Train xen kẽ nhiều chế độ cùng lúc (`0`=Solo, `1`=Duo, `2`=Squad) |
| `--pure-teams` / `--mixed-teams` | Tách team thuần Duo/Squad qua `/team_v2` (mặc định **BẬT**: RL không bao giờ chung team với Bot Thường) |
| `--bots-per-worker 40` | Số bot tối đa mỗi process Node.js (`1..80`, tối đa tổng **240 bot** WS) |
| `--rl-bc-record` | Chế độ ghi mẫu giáo viên NORL vào `models/bc_demos.jsonl` |
| `--rl-bc-train` / `--rl-bc-epochs 20` | Train mồi Behavior Cloning từ `bc_demos.jsonl` ra `policy_weights.json` |
| `--rl-device cpu\|cuda\|auto` | Chọn CPU hoặc GPU NVIDIA (`cuda`) cho PyTorch BC / PPO Trainer |
| `--rl-rollout-steps 1024` | Số bước rollout trước mỗi lần PPO update (mặc định `1024`, minibatch `128`, epochs `4`) |
| `--rl-lr 3e-4` / `--rl-ent-coef 0.01` | Learning rate AdamW và hệ số entropy khuyến khích khám phá |
| `--rl-minibatch-size` / `--rl-epochs` | Tùy chỉnh minibatch size và số PPO epochs mỗi update |
| `--rl-fresh` | Reset trọng số RL V3 về `v0` (train lại từ đầu) |
| `--rl-trainer-host` / `--rl-trainer-url` | Bind `0.0.0.0` cho LAN hoặc gắn nhiều terminal/máy vào cùng 1 PPO Trainer |
| `--rl-policy` | Đường dẫn tùy chỉnh tới file `policy_weights.json` |
| `SURVEV_AI_NORL_DIR` / `--ai-dir` | Chỉ định thư mục `survev_AI_NORL` nếu không nằm cùng thư mục cha |
| `SURVEV_AI_RL_DIR` / `--rl-ai-dir` | Chỉ định thư mục `survev_AI_RL` nếu không nằm cùng thư mục cha |
| `NODE_BIN` | Đường dẫn tới binary `node` (>= 18) nếu `node` chưa có trong `PATH` |
| `SURVEV_EXT_DIR` | Đường dẫn tới `survev_freefireaim_extension` (nếu dùng Chrome mode hoặc rebuild não) |

---

## 2. Các vấn đề hiện tại của RL V3 & Hướng cần cải thiện

Kiến trúc **RL Commander V3** đã giải phóng hoàn toàn tầng điều hướng/lựa chọn mục tiêu (`MOVE / LOOT / BREAK / EXIT / TEAM` + `HEAL` trên không gian 132 chiều + 16 tia Lidar World-frame) và giữ nguyên tầng phản xạ toán học (Aimbot, Bullet Lead, Ricochet, A* đa tầng, né lựu đạn). Tuy nhiên, V3 vẫn còn các giới hạn cần nâng cấp ở các phiên bản sau:

1. **Mạng MLP 1-tick chưa có trí nhớ chuỗi thời gian:**
   - Mạng hiện tại (`132 -> 256 -> 128`) chỉ quan sát snapshot tại đúng 1 tick quyết định (~2.5–4 Hz). Dù `WorldState` nhớ bản đồ và giữ Ghost Enemy 5 giây, policy chưa tự ghi nhớ diễn biến 5–30 giây trước (ví dụ: địch vừa bắn cạn băng, địch đang hồi máu sau vật cản hay mình vừa giả rút lui để dụ địch).
   - *Hướng nâng cấp:* nâng cấp lên **Recurrent PPO (LSTM / GRU)** hoặc **Frame Stacking** gọn nhẹ vẫn xuất được ra Node.js thuần.

2. **Thao tác vi mô chiến thuật vẫn phụ thuộc rule-based:**
   - RL V3 quyết định đi đâu, loot/đập món nào, thoát hầm hay về cứu/hỗ trợ đồng đội và khi nào được heal, nhưng chưa tự chủ động chọn **đổi slot súng theo tầm bắn**, **ném lựu đạn/smoke ép góc**, **đóng/mở cửa để bẫy địch** hay **khóa mục tiêu địch ưu tiên** khi có nhiều kẻ địch cùng lúc.
   - *Hướng nâng cấp:* mở thêm sub-head rời rạc gọn (hoặc tactical token) cho ném nade/smoke, dùng cửa và ưu tiên mục tiêu mà không làm chậm tốc độ bắn phản xạ.

3. **16 tia Lidar chưa phân biệt vật liệu vật cản & chưa có Entity Attention:**
   - 16 tia Lidar 360° (tầm `24u`) mới đo khoảng cách vật cản gần nhất và cờ bóng râm cover (`shadow`), chưa phân biệt tường xuyên đạn, tường nảy đạn, thùng nổ hay cửa kính/cửa đóng; đồng thời danh sách Top-3 địch / Top-6 loot / Top-4 break vẫn ở dạng vector cố định thứ tự.
   - *Hướng nâng cấp:* thêm kênh phân loại vật cản cho từng tia Lidar và áp dụng **Entity Self-Attention** lên tập địch / đạn / loot xung quanh.

4. **Tốc độ mô phỏng `1x`, Reward thưa & cần Self-Play League:**
   - Trận Survev chạy thời gian thực (`1x`), tín hiệu thắng/hòa/thua cuối trận thưa thớt; nếu chỉ train mãi với bot NORL cố định thì RL có thể học cách khai thác điểm yếu riêng của NORL thay vì chiến thuật tổng quát.
   - *Hướng nâng cấp:* kết hợp **Self-Play Pool** đối đầu với các checkpoint cũ trong `models/checkpoints/` xen kẽ với `NORL`, tinh chỉnh reward sinh tồn/sát thương sạch và hỗ trợ tua nhanh mô phỏng (`> 1x`) khi train offline.

5. **Phối hợp Squad đa tác tử (Multi-Agent CTDE):**
   - V3 đã nhận biết đồng đội gục (`downed`), khoảng cách/HP đồng đội gần nhất và ping `TEAM` (`ping_help`...) để tách/gom đội, nhưng các bot RL trong cùng Squad vẫn ra quyết định độc lập theo reward cá nhân, chưa học chia đồ/đạn, bọc lót chéo góc hay đồng bộ công nhà theo đội.

---

## 3. Kiến trúc hệ thống RL Commander V3 (+ Behavior Cloning Warm-Start)

- **`ai/rlPolicy.mjs` & `ai/extensionBrainFactory.mjs`:**
  - Tách rạch ròi **RL Commander** (toàn quyền quyết định đi đâu, gắn mác `LOOT` / `BREAK` / `EXIT` / `TEAM`, bật/tắt `HEAL`) và **Deterministic Rule-Based Reflexes** (Aimbot, Bullet Lead, Ricochet, Auto-Fire, đổi súng, nạp đạn, A* đa tầng dẫn đường qua cầu thang hầm Hydra & né lựu đạn).
  - Mạng Hybrid Actor-Critic: `Obs(132) -> Linear(256)+LN+Tanh -> Linear(128)+LN+Tanh`:
    - `cmd_head(13)`: Masked Categorical chọn `MOVE(0)`, `LOOT_0..5(1..6)`, `BREAK_0..3(7..10)`, `EXIT(11)`, `TEAM(12)`.
    - `move_head(2)`: Vector di chuyển tự do `(dx, dy)` trong không gian World XY khi chọn `MOVE`.
    - `heal_head(3)`: `AUTO(0)` / `HEAL(1)` / `NO_HEAL(2)`.
    - `critic(1)`: Ước lượng Value `V(s)`.
  - **132 chiều Observation:** trạng thái bản thân & súng/đạn/túi đồ (`0..15`), Top-3 địch (`16..27`), ngữ cảnh giao tranh & sát thương (`28..35`), vòng bo (`36..41`), Top-6 ứng viên `LOOT` (`42..71`), Top-4 ứng viên `BREAK` (`72..91`), ngữ cảnh thoát hầm/nhà & đồng đội/ping (`92..99`), và 16 tia Lidar 360° World-frame + cover shadow flags (`100..131`).
  - **Warm-start Behavior Cloning (tùy chọn rất khuyến nghị):** ghi mẫu từ giáo viên NORL (`--rl-bc-record` → `models/bc_demos.jsonl`), train mồi có giám sát (`--rl-bc-train`) rồi chạy tiếp `--rl-train` bằng PPO.
- **`ai/worldState.mjs` & `wsFrame.mjs`/`ws.mjs`/`protocol.mjs`:** giải mã/mã hóa nhị phân Survev thuần JavaScript qua RFC 6455 WebSocket kèm **2 tầng trí nhớ** (bản đồ bền vững + Ghost Enemy 5s + No-Blind-Fire Guard).
- **`models/policy_weights.json` & `models/training_metrics.csv`:** trọng số V3 (`schemaVersion: 3`) và log metrics (`models/checkpoints/` và `models/bc_demos.jsonl` được ignore khỏi Git).

### Rebuild não nền hoặc `defsData.mjs` (tùy chọn cho dev)

```bash
# Mặc định đọc ../survev_freefireaim_extension và ../tailored-survev-sourcecode/shared (hoặc truyền SURVEV_EXT_DIR / --shared)
python3 tools/buildExtensionBrain.py
python3 tools/buildBrowserRlBundle.py   # Xuất dist/rl_browser_bundle.js chạy Chrome/Headless/survev.io
python3 tools/extractDefs.py
```

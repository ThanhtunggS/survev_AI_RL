# Survev AI RL V2 (`survev_AI_RL` — Hierarchical RL + WebSocket)

Bộ não AI bot Survev tích hợp **Hierarchical Reinforcement Learning V2** chạy qua giao thức nhị phân WebSocket RFC 6455 (**0 dependency ngoài** khi inference bằng Node.js), huấn luyện trực tiếp với **PyTorch Masked PPO** và **Live Web Dashboard** từ `AI_training`.

---

## 1. Hướng dẫn cài đặt & sử dụng tổng (Linux / macOS & Windows)

### Yêu cầu hệ thống

- **Git**
- **Node.js >= 18** (khuyên dùng **v22 LTS**)
- **Python >= 3.10** (để chạy launcher, trainer PyTorch và Web Dashboard)

### Cấu trúc thư mục chuẩn

Để train RL trong môi trường game Survev thật (đủ map, vật phẩm, vòng bo, tòa nhà), bạn nên tải thêm **mã nguồn Survev** (`survev-master` để chạy Local Survev Server) cùng **3 repository AI** đặt chung một thư mục cha (ví dụ `survev-workspace/`):

```text
survev-workspace/
├── survev-master/      # Mã nguồn game Survev (để bật Local Survev Server khi train thật)
├── AI_training/        # Launcher, PyTorch Masked PPO Trainer & Live Web Dashboard
├── survev_AI_NORL/     # Bot cổ điển (rule-based) làm đối thủ chuẩn & baseline
└── survev_AI_RL/       # Repo này (bot RL V2 + weights + metrics)
```

> - **Lưu ý:** nếu chỉ muốn test nhanh offline bằng `--mock`, bạn không bắt buộc phải tải `survev-master`, nhưng Mock Server chỉ là môi trường giả lập đơn giản — muốn train RL đạt chất lượng thật, hãy tải `survev-master` (hoặc trỏ `--url` tới một Survev server đang chạy sẵn).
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

Khuyến nghị bật Local Survev Server từ mã nguồn `survev-master` trước (xem `README` của `survev-master`, cài `pnpm install` và chạy dev server trên cổng `8000`/`8001`/`3000`), sau đó thả hỗn hợp bot NORL + bot RL để RL học trong môi trường game thật:

- **Linux / macOS:**
  ```bash
  cd AI_training
  python3 launch_bots.py --ws-bot --url http://127.0.0.1:8000 --region local --mode 0 --normal-count 6 --rl-count 6 --rl-train
  ```
- **Windows:**
  ```bat
  cd AI_training
  run.bat --ws-bot --url http://127.0.0.1:8000 --region local --mode 0 --normal-count 6 --rl-count 6 --rl-train
  ```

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

- **Live Web Dashboard:** khi chạy qua `AI_training`, mở trình duyệt tại `http://127.0.0.1:8766` để xem Win Rate, Kills, Damage, Reward, Policy Loss, Radar chiến thuật V2 và bảng đối đầu **NORL vs RL** trực tiếp.
- **Tiếp tục train (Resume):** mặc định `rl_trainer.py` tự nạp `survev_AI_RL/models/policy_weights.json` và ghi nối tiếp vào `models/training_metrics.csv`.
- **Train lại từ con số 0 (Reset):**
  - Linux / macOS: `.venv/bin/python rl_trainer.py --fresh` (hoặc xóa/đổi tên `models/policy_weights.json` trước khi chạy `launch_bots.py --rl-train`).
  - Windows: `.venv\Scripts\python rl_trainer.py --fresh`
- **Dừng train an toàn:** nhấn **`Ctrl + C`** một lần trong terminal để trainer lưu bản weights mới nhất trước khi thoát.

### Biến môi trường & cờ tùy chọn

| Biến / Cờ | Công dụng |
|---|---|
| `SURVEV_AI_NORL_DIR` / `--ai-dir` | Chỉ định thư mục `survev_AI_NORL` nếu không nằm cùng thư mục cha |
| `SURVEV_AI_RL_DIR` / `--rl-ai-dir` | Chỉ định thư mục `survev_AI_RL` nếu không nằm cùng thư mục cha |
| `--rl-policy` | Đường dẫn tùy chỉnh tới file `policy_weights.json` |
| `--rl-device cpu\|cuda\|auto` | Chọn CPU hoặc GPU NVIDIA cho PyTorch PPO |
| `--rl-rollout-steps 1024` | Số bước rollout trước mỗi lần PPO update |
| `NODE_BIN` | Đường dẫn tới binary `node` (>= 18) nếu `node` chưa có trong `PATH` |
| `SURVEV_EXT_DIR` | Đường dẫn tới `survev_freefireaim_extension` (nếu dùng Chrome mode hoặc rebuild não) |

---

## 2. Các vấn đề hiện tại của RL & Hướng cần cải thiện

Dù phiên bản **Hierarchical RL V2** đã mở rộng thêm **4 chiều điều khiển di chuyển chiến thuật trong combat** và **16 tia Lidar 360°**, mô hình hiện tại vẫn còn một số giới hạn cốt lõi về **trí thông minh** và **sự tự do lựa chọn**:

1. **Giới hạn sự tự do lựa chọn (tối ưu 14 biến số Macro cố định + 4 biến Tactical hẹp):**
   - Ở tầng Macro, mạng RL hiện tại **chỉ học 14 hệ số nhân trọng số** (`exp(clamp(a, -1.2, 1.2))` trong khoảng `0.30x..3.32x`) đè lên các hàm điểm hardcoded của bot cổ điển (`combatEngage`, `combatRetreat`, `outOfAmmoRetreat`, `healPriority`, `boostPriority`, `lootGun`, `lootAmmo`, `lootArmor`, `lootScopePack`, `farmContainer`, `gasRotate`, `airdrop`, `explore`, `engageRangeD0`).
   - Điều này khiến RL **không thể tự do chọn mục tiêu cụ thể** (nên bắn địch A yếu máu hay địch B đang áp sát), **không tự quyết định đổi súng theo tình huống**, **không chủ động ném lựu đạn/smoke, đóng/mở cửa hay bẫy địch** — tất cả vẫn phụ thuộc hoàn toàn vào logic rule-based bên dưới.
   - *Hướng nâng cấp:* chuyển sang **Hybrid Discrete + Continuous Action Space** hoặc **Hierarchical Option-Critic**, cho phép RL trực tiếp chọn hành động chiến thuật rời rạc (đổi slot súng, ném frag/smoke, dùng cửa/cover, khóa mục tiêu ưu tiên) kết hợp vector di chuyển liên tục.

2. **Trí thông minh ngắn hạn — Mạng MLP chưa có trí nhớ chuỗi thời gian:**
   - Mạng hiện tại là MLP không trạng thái (`76 -> 256 -> 128 -> 18`), chỉ quan sát snapshot tại đúng 1 tick. Dù `WorldState` có trí nhớ bản đồ và giữ Ghost Enemy 5 giây, policy không tự nhớ được diễn biến 5–30 giây trước (ví dụ: địch vừa bắn hết băng đạn, địch đang hồi máu sau thùng, hay mình vừa giả rút lui).
   - *Hướng nâng cấp:* thay MLP bằng **Recurrent PPO (LSTM / GRU)** hoặc **Frame Stacking / Sequence Transformer** gọn nhẹ để bot có suy luận chiến thuật nhiều bước theo thời gian.

3. **Nhận thức không gian & chiến trường nhiều người còn thô:**
   - 16 tia Lidar 360° (tầm `24u`) mới đo khoảng cách tới vật cản gần nhất và cover shadow flag, chưa phân biệt loại vật cản (tường xuyên đạn / tường nảy đạn / thùng nổ / cửa đóng mở / cầu thang) và chưa biểu diễn tốt các kịch bản nhiều kẻ địch kẹp góc (third-party).
   - *Hướng nâng cấp:* thêm kênh phân loại vật cản cho từng tia Lidar và dùng **Entity Attention** cho top-K kẻ địch, đạn bay tới và vật phẩm xung quanh.

4. **Tốc độ thu thập dữ liệu, Reward Shaping & Đa dạng đối thủ:**
   - Một trận Survev thực tế chạy thời gian thực (`1x`) nên rollout khá chậm, tín hiệu thắng/thua cuối trận thưa thớt, dễ bị *reward hacking* theo reward trung gian hoặc overfit nếu chỉ tập luyện đối đầu với bot NORL cố định.
   - *Hướng nâng cấp:* xây dựng **Self-Play Pool / League Training** (đấu với các checkpoint cũ + NORL), cân bằng lại reward sinh tồn/sát thương sạch, và hỗ trợ headless simulation tăng tốc (`> 1x`) khi train offline.

5. **Chưa hỗ trợ chiến thuật đồng đội (Duo / Squad):**
   - Observation và reward hiện chỉ tối ưu cho Solo, chưa có thông tin vị trí/máu đồng đội, hành vi cứu nhau (revive), chia đạn/giáp hay kẹp gọng kim (multi-agent CTDE).

---

## 3. Kiến trúc hệ thống Hierarchical RL V2

- **`ai/rlPolicy.mjs`:**
  - Mạng Actor-Critic: `Obs(76) -> Linear(256) + LayerNorm(1e-5) + Tanh -> Linear(128) + LayerNorm(1e-5) + Tanh -> Actor Mu(18) + Critic Value(1)`.
  - **76 chiều Observation:** trạng thái sinh tồn/vũ khí/giáp/đạn/bo, **16 tia Lidar 360°** (`24u`), và **cover shadow flags**.
  - **18 chiều Action:** `0..13` (14 Macro multipliers) + `14..17` (4 Tactical Combat Steering: `tactForwardBack`, `tactLeftRight`, `tactStepScale`, `tactHealBias`) áp dụng **Contextual Action Masking** (chỉ mở trong giao tranh và dẫn qua A* để tránh kẹt tường/vật cản).
  - Nhịp quyết định: **4 Hz** trong combat / **2 Hz** ngoài combat; hot-reload trọng số không gián đoạn từ `models/policy_weights.json`.
- **`ai/extensionBrainFactory.mjs` & `ai/extensionBridge.mjs`:** nền tảng 39 module AI cổ điển + **2 tầng trí nhớ** (bản đồ bền vững từ `MapMsg.objects` + Ghost Enemy 5s có bounded dead-reckoning 1.2s + negative sighting) + **No-Blind-Fire Guard** chặn bắn mù vào ghost enemy.
- **`ai/worldState.mjs` & `wsFrame.mjs`/`ws.mjs`/`protocol.mjs`:** giải mã/mã hóa nhị phân Survev thuần JavaScript qua RFC 6455 WebSocket.
- **`models/policy_weights.json` & `models/training_metrics.csv`:** trọng số đã huấn luyện và log metrics qua các phiên bản (thư mục `models/checkpoints/` được ignore khỏi Git).

### Rebuild não nền hoặc `defsData.mjs` (tùy chọn cho dev)

```bash
# Mặc định đọc ../survev_freefireaim_extension và ../survev-master/shared (hoặc truyền SURVEV_EXT_DIR / --shared)
python3 tools/buildExtensionBrain.py
python3 tools/extractDefs.py
```

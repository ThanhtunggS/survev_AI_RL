# Survev AI_brain (Full Extension AI + Integrated WebSocket)

Hệ thống não bot Survev độc lập tại `~/AI_brain`, chạy **nguyên vẹn 39 module AI gốc** từ [survev_freefireaim_extension](file:///home/tung/survev_freefireaim_extension) kết nối trực tiếp qua giao thức nhị phân WebSocket RFC 6455 — không cần `npm install` hay trình duyệt Chrome.

## Cấu trúc chính

- `ai/extensionBrainFactory.mjs`: bộ não AI đầy đủ (37 module `src/*` + `survev_melee_assist.js` + `survev_frag_assist.js`), build bởi `tools/buildExtensionBrain.py`.
- `ai/worldState.mjs`: tái dựng trực tiếp world state từ gói WebSocket nhị phân (`UpdateMsg`, `MapMsg`, `JoinedMsg`, `PickupMsg`, đạn, gas, tòa nhà, cửa, tầng hầm), kèm **2 tầng trí nhớ**:
  - **Trí nhớ bản đồ & cấu trúc bền vững**: seed chướng ngại vật tĩnh / tòa nhà / cầu thang từ `MapMsg.objects` và lưu bền vững tường, cửa (`closedPos`), nhà, cầu thang suốt trận khi server cull (`delObjIds` lúc zoom co lại); dọn vật thể phá hủy được theo TTL & negative sighting.
  - **Trí nhớ địch 5 giây (Ghost Enemy)**: giữ snapshot kẻ địch khi bị server ngừng stream (vd. đi vào nhà thu hẹp zoom), dead-reckoning có giới hạn 1.2s chặn bởi tường, tự xóa sớm khi thấy `KillMsg` hoặc nhìn thoáng trong tầm zoom mà không có địch (negative sighting).
- `ai/extensionBridge.mjs`: cầu nối 1:1 giữa `WorldState` và `SURVEV_GLOBAL` (33 Hz, Auto-Rejoin khi hết trận/chết), tích hợp **No-Blind-Fire Guard** chặn tuyệt đối bắn mù vào ghost enemy trong khi vẫn giữ pre-aim, né cover và đuổi mục tiêu.
- `wsFrame.mjs` + `ws.mjs` + `protocol.mjs` + `wsBotClient.mjs`: RFC 6455 WebSocket client/server tích hợp sẵn và encoder/decoder nhị phân Survev.
- `mockServer.mjs`: Mock Server độc lập hỗ trợ `/api/site_info`, `/api/find_game_v2`, `/health` và `/play`.
- `index.mjs` + `run.sh`: CLI tương tác & bảng telemetry live (chạy bằng Node.js `v22`).

## Cách chạy

### 1. Qua giao diện `AI_training` (gọi trực tiếp `~/AI_brain`)

```bash
/home/tung/AI_training/run.sh
# hoặc chạy thẳng bằng CLI vào Local Survev Server:
python3 /home/tung/AI_training/launch_bots.py --ws-bot --url http://127.0.0.1:8000 --region local --mode 0 --count 4 --name BotTrain
```

### 2. Chạy trực tiếp từ `~/AI_brain`

```bash
cd /home/tung/AI_brain
./run.sh                    # Menu tương tác chọn server, chế độ chơi & bot
./run.sh --self-test        # Self-test offline với Mock Server
./run.sh --api http://127.0.0.1:8000 --region local --mode 0 --count 5 --name BotAI
./run.sh --ws ws://127.0.0.1:9000/play --token <joinToken> --name BotAI
```

## Rebuild não AI hoặc `defsData.mjs`

```bash
cd /home/tung/AI_brain
python3 tools/buildExtensionBrain.py   # Đồng bộ lại từ ~/survev_freefireaim_extension
python3 tools/extractDefs.py           # Cập nhật từ ~/survev-master/shared/defs
```

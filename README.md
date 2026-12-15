# itercad-training-status

IterCAD SFT/RL 训练状态页（仿 [gpu-jobs-status](https://starrynight517.github.io/gpu-jobs-status/)）。

- **页面**: https://brain-labbb.github.io/itercad-training-status/
- **数据**: `data.json`，由 `update_status.py` 每 10 分钟 SSH 只读探测 ppu7 生成并推送（GitHub Pages 自动重建）
- **内容**: 训练 loss / grad_norm / token_acc 曲线（来自 ms-swift `logging.jsonl`）、16 卡 GPU 实测、8000/8001 推理服务健康、checkpoint 列表、磁盘余量
- **手动刷新**: `python3 update_status.py`

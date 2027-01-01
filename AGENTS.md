# PLA 复现

- 目标是验证 Wang 等（2026）论文 §2.3 的 SHG-SIM 重建与胶原纤维轮廓面积计算。详见 [README.md](README.md)。
- 在本目录执行 `.\.venv\Scripts\python.exe -B demo.py` 和 `.\.venv\Scripts\python.exe -B -m unittest -v`。插图对照需加 `--pdf` 并传入用户提供的原版 PDF。
- Python、NumPy、SciPy、OpenCV 为核心依赖。版本见 requirements.txt。
- sim.py 负责重建，pla.py 提供分割、统计与命令行，demo.py 处理仿真和论文插图。输出放在 results/。真实样本请单独指定输出目录。
- 2026-12-18 已验证合成栈和图 3、图 5 的插图流程。后续如取得原始帧、光学标定与区域标注，再做定量校验。不能把插图结果当作患者级统计。

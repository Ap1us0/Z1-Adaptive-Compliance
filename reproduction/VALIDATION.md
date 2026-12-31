# V4 换机复现记录

基线为 Ap1us0/Z1-Adaptive-Compliance 的提交 bb237e8f5aa37b8165599d19b6b634c93aebcac9。在原 Windows 主机上通过 GitHub Desktop 重新克隆到独立目录，原快照清单的 344 项校验通过。原程序、仿真 XML 和权重未改动。

## 环境与结果

- 使用 Conda 缓存里的基础 Python 3.11.18 包创建空前缀，初始只有 packaging、pip、setuptools 和 wheel。关闭用户 site-packages，清空 PYTHONPATH，使用 pip 安装 requirements-cpu.txt 并以可编辑形式安装本项目。pip check 无冲突。另在隔离模式下核实 PyTorch 和 MuJoCo 来自新前缀，项目来自新克隆目录。
- Windows CPU 推理，PyTorch 2.6.0+cpu、MuJoCo 4.2.0。精确版本见 [Windows 依赖快照](requirements-win311.txt)。这是同机换目录和换环境验证，未在另一台计算机、Linux 或 GPU 训练环境复测。
- 原 29 项测试与新增 10 项测试全部通过。18 个检查点加载正常。9 个最佳模型分别回放第一个测试场景，到位标志和加加速度均方根与归档值一致。TorchScript 与非对称 SAC 种子 42 的最佳模型输出匹配。
- 使用原始回合 CSV 复算全部、共同成功及冻结组对照。没有重新训练，也没有重新计算所有场景的物理轨迹。
- [逐回合对齐报告](parity.json) 覆盖 8 个代表回合、1,277 帧。55 维观测与 4 维动作的最大绝对误差均为 0。随附重载样例共 132 帧，仅用于离线验证。没有接入真实机械臂。
- 视频采集使用原仿真环境运行新克隆的代码，编码使用独立的 imageio-ffmpeg。两种控制方法分别回放编号 0 和 8 的场景，结束时对照归档的加加速度均方根、终点误差、原始峰值力。视频为 1920 × 1080、25 fps、818 帧、32.72 秒，无音轨。

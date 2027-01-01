# 宇树 Z1 强化学习自适应柔顺控制

燕山大学本科毕业设计 · 刘峰。当前基线为 **V4，夹爪夹持 T 形推板，MuJoCo 仿真，三种子评估完成**。下一阶段在深圳核对 Z1 接口、开展 Sim2Real。

[**Z1 Lab 交互学习站**](learning-site/) · 6 个模块、18 节课，含仿真视频、导纳调参、源码导读和答辩练习。下载 [Z1-Lab.html](https://raw.githubusercontent.com/Ap1us0/Z1-Adaptive-Compliance/main/learning-site/Z1-Lab.html) 后可离线学习。

[换机复现记录](reproduction/VALIDATION.md) · [离线回放及 CSV 格式](reproduction/OFFLINE.md) · [1080p 仿真对照视频](academic/videos/Z1-V4-Adaptive-Admittance.mp4)

## 在新电脑从这里开始

下载完整仓库或解压离线包，进入含 pyproject.toml 的根目录。推荐短英文路径。先用已有模型验证，不需要重训，也不需要接机器人。以下命令适用于有 Git 和 Conda 的终端。已解压时省略前两行。

~~~sh
git clone https://github.com/Ap1us0/Z1-Adaptive-Compliance.git
cd Z1-Adaptive-Compliance
conda create -n z1-v4 python=3.11 pip -y
conda activate z1-v4
python reproduction/check_files.py
python -m pip install -r reproduction/requirements-cpu.txt
python -m pip install -e . --no-deps
python -m pytest -q
python reproduction/results.py
python reproduction/smoke.py
python reproduction/offline_replay.py --csv reproduction/sample/Heavy-Rough.csv
~~~

软件包需联网下载。原机 Windows、Python 3.11.18、PyTorch 2.6.0+cu124、MuJoCo 4.2.0。requirements-cpu.txt 固定主要依赖版本，torch 不带本机 CUDA 后缀，脚本指定 CPU。完整原机版本清单见 reproduction/environment-observed.txt，不能直接当作跨平台安装命令。若目标系统无法安装精确版本，可另建环境用 python -m pip install -e ".[test]" 并复核以下结果。旧版视频脚本还可能需要 imageio-ffmpeg 和中文字体。

- check_files.py 用 SHA-256 验证原始快照。自己改过源文件或重跑覆盖后会提示变化。
- 独立环境中原有 29 项测试和新增 10 项离线测试均通过。results.py 从 48 组推物数据重算报告值。预期输出 9.972、2.819、3.808、2.778，依次为相对优化固定组的全样本和共同成功组降幅、相对冻结组降幅、到位率提升百分点。
- smoke.py 加载 18 份权重，9 个最佳模型分别回放第一组测试，检查到位结果和加加速度均方根，并比对 TorchScript 输出。原机结果见 reproduction/smokeZ.log.txt。只加载可信权重。
- 改代码前保留此版本。原评估脚本会覆盖同名结果。建议另开工作树或复制到实验目录。

## 找文件

|路径|内容|
|---|---|
|academic/00-requirements|任务书、中期与开题模板、学校撰写范例|
|academic/01-proposal|开题报告黑白框图版、开题答辩 9 页及讲稿|
|academic/02-midterm|中期报告三种子对照精修版 7 页、中期答辩 13 页及讲稿|
|academic/figures、academic/videos、academic/history|报告用图、V4 对照与历史演示视频、旧版报告及 V2/V3 快照。历史视频不能作为 V4 真机证据|
|src/z1_compliance/v4、scripts/v4_*、tests|仿真、策略、观测器、控制、训练和评估|
|assets/robots/z1、assets/scenes/v4_t_paddle.xml|模型、网格、上游来源和许可、V4 场景|
|outputs/v4/runs|3 算法 × 3 种子。每次含 best_model.pt、final_model.pt、配置、训练与评估日志|
|outputs/v4/stage2、eval_3seed、gradient（均在 outputs/v4 下）|固定基线、逐回合记录、置信区间、抗扰及力估计实验|
|outputs/v4/actor_only/actor_v4.ts|推理用 TorchScript。已通过数值比对，匹配 asymmetric_s42/best_model.pt|
|[真机交接说明](reproduction/SIM2REAL.md)|观测顺序、动作含义、实机信号缺口与验证顺序|
|docs/README_V3.md、AUDIT_REPORT.md|早期工程说明。旧绝对路径、旧模型和旧结论仅供回溯|

## 复算、再评估和训练

最轻量的核对是 python reproduction/results.py。重新出图可运行 python reproduction/learnrev.py 和 python reproduction/figEN.py，第二个读取 academic/figures/smooth.csv。原生图表见答辩文件。

在**独立副本**中执行以下命令，使用已保存的 9 个最佳模型并复用 stage2/episodes.csv 的非学习基线。默认开启 8 个进程，内存有限可在副本中将 max_workers 调小。评估脚本会更新 outputs/v4/eval_3seed。

~~~sh
python scripts/v4_multiseed_eval.py
~~~

可选重训示例，输出到忽略目录。原有配置来自 train_config.json，评估间隔根据 eval_history.csv 核实。重训结果受硬件与随机性影响，不能保证逐位一致。

~~~sh
python scripts/v4_train_sac.py --mode asymmetric_sac_dr --estimator gmo --inner-freq 500 --total-steps 120000 --warmup-steps 4000 --eval-interval 15000 --num-envs 6 --utd 0.5 --seed 42 --device cuda:0 --out-dir outputs/local/asymmetric_s42
~~~

其余模式 standard_sac、symmetric_sac_dr。种子 42、123、2026。为每次运行指定不同输出目录。训练必须使用目标设备支持的 PyTorch 构建。没有 GPU 可将设备改为 cpu，耗时会不同。

## 已知边界

六类中五类的三种子平均运动更平滑，四类三个种子方向一致。双方均未完成强侧向扰动测试，这八组贡献约 79.7% 的全样本加加速度均方根差。共同成功 39 组的改善为 2.82%。在线与冻结参数比较的配对置信区间包含零。撤力探测中 probe_done 仅表示运行结束。项目没有完成真机部署，也未承诺到位率、峰值力或实机安全性提升。

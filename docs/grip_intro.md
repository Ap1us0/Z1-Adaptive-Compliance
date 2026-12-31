# V3 原装夹爪实验

本版新增闭爪直推和自由夹持 T 型推板。先阅读 outputs/v3/夹爪评测.md 中的假设、力估计漏检及限制。V2 的原始实验说明保留在下方。默认交互窗口为夹持 T 型挡板，使用 --tool direct 切换闭爪，使用 --tool v2 可恢复上一版。V3 沿用 V2 的非对称 SAC 最优权重，未连接实机。

在工程目录下运行以下 PowerShell 命令。重跑对比会更新同名结果。

~~~powershell
$py = 'D:\Miniconda3\envs\z1-compliance\python.exe'
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
& $py scripts/visualize_policy.py --tool direct --case 10 --episodes 1
& $py scripts/visualize_policy.py --tool t --case 10 --episodes 1
& $py scripts/build_gripper.py
foreach ($tool in 'direct','t') {
    foreach ($mode in 'Medium','Stiff','SAC') {
        & $py scripts/compare_grip.py $tool $mode
    }
    & $py scripts/freeze_grip.py $tool
}
& $py scripts/grip_summary.py
& $py -m pytest -q
~~~

可选离线回放脚本为 scripts/gripper_video.py --out demo.mp4 --cases 2 10 18 22，需安装 imageio-ffmpeg。训练脚本新增 --tool direct 或 --tool t，可指定新的 --out-dir 做专项训练。不要覆盖 V2 权重。直接使用 XML 查看器不会执行夹持初始化，需由 GripEnv 重置场景。原始夹爪 MJCF 保持不变。

---


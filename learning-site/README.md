# Z1 Lab · 从零学会机械臂自适应柔顺控制

课程共 6 个模块、18 节课。先看 Z1 推送物块的视频，再动手调节刚度和阻尼，最后对照 V4 源码、三种子实验数据和答辩练习复习。

## 开始学习

- **单文件版**　[下载 Z1-Lab.html](https://raw.githubusercontent.com/Ap1us0/Z1-Adaptive-Compliance/main/learning-site/Z1-Lab.html)。把文件保存到电脑，用 Chrome 或 Edge 打开。若浏览器显示源码，按 Ctrl+S 将它保存为 HTML 文件。视频、图片和课程均已内嵌。
- **源码版**　下载完整的 learning-site 文件夹，保留目录结构，打开 index.html 即可。也可以从仓库根目录运行 `python -m http.server 8000 --bind 127.0.0.1 --directory learning-site`，然后访问 http://127.0.0.1:8000/ 。

课后答对自测题会记录进度。笔记、收藏和答辩草稿保存在当前浏览器。不同设备、浏览器或打开方式之间不会自动同步。

## 更新课程

课程正文在 `course.js`，交互逻辑在 `app.js`，样式在 `style.css`。`data.js` 保存 V4 教学用的源码快照、两种负载的回放记录和三种子对照数据。更新课程后，在仓库根目录运行 `python learning-site/build_offline.py` 重新生成单文件版。打包仅依赖 Python 3 标准库。

## 实验范围

导纳调参使用教学用单轴模型。轨迹回放使用 MuJoCo 仿真记录，网站不会连接机器人。完整复现命令见[项目说明](../README.md)，离线验证步骤见[回放说明](../reproduction/OFFLINE.md)。

[Unitree 许可](unitree-license.txt) · [Lucide 许可](lucide-license.txt)

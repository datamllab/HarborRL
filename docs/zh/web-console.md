# 使用本地 Web 控制台

[English](../web-console.md) · [中文手册](README.md)

```bash
harborrl web --workspace "$WORKSPACE"
```

保持服务终端开启。每个工作目录由一个进程持有，一次执行一个作业。按[向导](configuration-wizard.md)准备输入，检查本地文件，核对生成的 YAML。保存新配置，查看试运行计划，再执行 doctor，然后启动训练。Windows 支持配置与试运行；在线 doctor 和训练需要 POSIX 控制端及相应的训练环境。

## 作业与关闭

每个作业保存输入快照、`job.json` 和 `console.log`。Runs 页面显示控制端日志末尾，有独立 GPU 日志时一并显示。控制端没有新日志时，不能据此判断 GPU 进度。Stop 请求中断作业，关闭浏览器标签页不会终止作业。等待清理完成后才能复用资源。

崩溃后，`unknown` 状态会阻止启动新作业。检查目标进程、共享记录及 Sandbox 清理证据，确认外部清理完成后才能点击 **Confirm cleanup**。确认操作只记录人工核验结果，不会向旧记录中的 PID 发送信号。

## 连接远程控制端

先在控制端启动服务，再从工作站转发其回环端口。在本地打开服务输出的网址时保留 token 片段。会话 token 同时保护读写操作，请妥善保管；此单用户服务不得通过公共代理暴露。

```bash
harborrl web --workspace "$WORKSPACE" --port 8765 --no-browser
```

```bash
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 "$CONTROLLER"
```

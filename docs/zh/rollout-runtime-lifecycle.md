# 恢复 rollout 运行环境

[English](../rollout-runtime-lifecycle.md) · [中文手册](README.md)

## GPU 布局

在试运行中查看解析出的命令。`deployment.layout: colocate` 要求 actor、rollout 和总 GPU 数一致，此时才向 Slime 传递 `--colocate`。分离部署分别分配训练与推理资源。

## 轨迹封存与内存

关闭一次尝试后，其凭据被撤销。封存时先等待在途请求结束，再持久化 `trace.json`，然后释放完整轮次和错误信息。重复封存读取不可变记录，写入失败则保留内容以便重试。系统保留精简的身份记录，以检查唯一性及策略版本准入条件。

## 清理异常后恢复

未解决的 `cleanup-required.json` 会阻止 Docker 与 Sandbox 接纳新尝试，重启后仍然有效。检查尝试级和执行器子目录中的记录，在资源所属主机确认相应资源已删除。保留其他证据，仅处理已确认解决的标记。Sandbox 清理欠账须经[独立核验](sandbox-rollout.md#independent-cleanup-and-admission-debt)。归属不明时继续阻止准入。

## 嵌入式事件循环

连续的 Slime 同步调用共享缓存的运行环境、事件循环及信号量。更换配置前，在两次调用之间且没有活动事件循环时执行 `harborrl.rollout.runtime.close_runtime()`。它会取消并等待任务结束，关闭网关、执行器和事件循环。跨循环复用会触发 `RuntimeLifecycleError`。RolloutService 有自己的常驻循环。

# 服务器 tmux 空闲邮件提醒

面向运行 GRIP-CU 的 Linux 单卡服务器，使用当前用户的默认 tmux 服务。仅当监测到工作从忙碌转为空闲时，向配置的 126 邮箱发一次状态邮件。发件人与收件人为同一账号。程序不训练模型，不停止实验，也不创建新的 tmux 会话。

## 触发条件

1. 进程每 60 秒检查 tmux 活跃窗格和 `ccfb_gpu.lock`。无子进程的普通交互 shell 视为空闲。脚本、子进程、等待中的队列和其他活动命令保持忙碌状态。启动时已空闲不会发送。
2. 队列释放后检查 GPU。优先检查显存和利用率。若 NVML 与驱动版本不符，检查本用户打开的 GPU 设备和 CUDA 剩余显存。采样失败时暂停判定。连续确认空闲至少 180 秒后才进入发送步骤。
3. 当本轮包含 Stage 1 时，只有队列明确完成、证据包有 8 组主比较与 18 个模型并通过参考结果校验，才在邮件中写明实验成功。否则报告未完成或未能确认。普通任务仅报告空闲状态。
4. SMTP 登录验证通过后方可发信。认证配置缺失时等候授权，发送失败时延迟重试。若新工作开始，旧的空闲提醒失效。SMTP 服务接受邮件后，程序等待下一次忙碌状态。

## 部署和授权

从实验根目录执行。脚本需要 Python 3.10+ 和项目已配置的 grip-exp 环境。

```bash
dir="$HOME/.local/share/grip-idle-mail"
install -d -m 700 "$dir"
install -m 600 scripts/server_idle_alert/idle.py "$dir/idle.py"
python3 -I -B "$dir/idle.py" init "$MAIL_ACCOUNT"
python3 -I -B "$dir/idle.py" start
python3 -I -B "$dir/idle.py" authorize
python3 -I -B "$dir/idle.py" status
```

`MAIL_ACCOUNT` 指本人 126 邮箱地址。使用交互终端执行 `authorize`，按[网易邮箱的授权码指引](https://help.mail.126.com/faqDetail.do?code=d7a5dc8471cd0c0e8b4b8f4f8e49998b374173cfe9171305fa1ce630d7f67ac286624f309a1a7089)取得独立客户端授权码。程序通过 TLS 登录 smtp.126.com 的 465 端口，验证登录时不发送邮件。

授权码以明文保存在服务器用户私有目录的 `smtp.auth` 文件中，权限为 600。能访问同一 Unix 账户的人和系统管理员也能使用它。请使用可单独撤销的授权码，切勿加入仓库、命令行参数、聊天或日志。停止使用时可在网易邮箱设置中撤销授权。

## 维护

`start` 使用文件锁保证单实例，进程在 SSH 断开后继续运行。服务器重启后需再次执行 `start`。状态和 PID 文件在同一私有目录，`status` 不输出授权码。需要停止时先核对 `monitor.pid` 与对应命令行，再终止该监测进程。无需操作实验会话。

```bash
python3 -B scripts/server_idle_alert/test_idle.py
```

离线测试使用临时目录和模拟的邮件服务。它覆盖持续空闲、间歇任务、队列锁、显卡占用、待授权、失败重试、空 shell 和异常退出。

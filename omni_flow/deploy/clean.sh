#!/bin/bash

# ============Kill Defunct============
red_echo() {
    echo -e "\033[31m$1\033[0m"
}

echo "开始扫描并清理所有僵尸进程..."

# 获取所有僵尸进程的 PID 和父进程 PPID
ps -eo pid,ppid,stat,comm | grep "Z" | awk '{print $1, $2}' | while read -r pid ppid; do
    if [ -n "$pid" ] && [ -n "$ppid" ]; then
        red_echo "发现僵尸进程: PID=$pid (父进程 PPID=$ppid)"
        
        # 终止父进程（若父进程不是 1，即非 init/systemd）
        if [ "$ppid" -ne 1 ]; then
            red_echo "终止父进程: PPID=$ppid"
            kill -9 "$ppid" 2>/dev/null || red_echo "警告: 无法终止父进程 PPID=$ppid"
        fi
        
        # 尝试清理僵尸进程（通常系统会自动回收）
        red_echo "清理僵尸进程: PID=$pid"
        kill -9 "$pid" 2>/dev/null
    fi
done

# 验证清理结果
red_echo "清理完成，剩余僵尸进程："
ps aux | grep "defunct" || red_echo "无残留僵尸进程"

# ============Kill sglang============
# Clean SGLang processes
kill -9 $(ps aux | grep 'sglang' | grep -v 'grep' | awk '{print $2}')
kill -9 $(ps aux | grep 'processing' | grep -v 'grep' | awk '{print $2}')
kill -9 $(ps aux | grep 'spawn' | grep -v 'grep' | awk '{print $2}')
kill -9 $(ps aux | grep 'test' | grep -v 'grep' | awk '{print $2}')
kill -9 $(ps aux | grep 'run' | grep -v 'grep' | awk '{print $2}')
kill -9 $(ps aux | grep 'triton' | grep -v 'grep' | awk '{print $2}')

# Clean all GPU processes if any argument is provided
if [ $# -gt 0 ]; then
    # Check if sudo is available
    if command -v sudo >/dev/null 2>&1; then
        sudo apt-get update
        sudo apt-get install -y lsof
    else
        apt-get update
        apt-get install -y lsof
    fi
    kill -9 $(nvidia-smi | sed -n '/Processes:/,$p' | grep "   [0-9]" | awk '{print $5}') 2>/dev/null
    lsof /dev/nvidia* | awk '{print $2}' | xargs kill -9 2>/dev/null
fi

redis-cli flushall && echo "Redis cleared" && rm -f /tmp/omni_flow*.ipc && echo "IPC files cleared" && ls /tmp/omni_flow*.ipc 2>/dev/null || echo "No IPC files left"
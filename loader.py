import torch
import numpy as np
import random
from queue import Queue
from threading import Thread
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import TensorDataset, DataLoader

# 配置写在外面作为全局常量，保持函数签名干净
NUMS = list(range(1200000, 45600000 + 1, 1200000))
BS = (2048 * 2 - 512) * 11
PRE = "data/processed/_"
TAIL = ".npz"

def get_data():
    """自动化非阻塞懒加载生成器"""
    q = Queue(maxsize=2) # 缓冲区，防止内存溢出

    def producer():
        files = NUMS.copy()
        while True:
            random.shuffle(files)
            for i in range(0, len(files), 4):
                chunk = files[i:i+4]
                if len(chunk) < 4: continue
                
                # 多线程并行读取 4 个文件
                with ThreadPoolExecutor(max_workers=4) as pool:
                    def read(n):
                        d = np.load(f"{PRE}{n}{TAIL}")
                        return [torch.from_numpy(d[k]) for k in ['states', 'actions', 'values']]
                    res = list(pool.map(read, chunk))

                # 拼接并封装成 DataLoader
                ds = TensorDataset(
                    torch.cat([r[0].float() for r in res]),
                    torch.cat([r[1].long() for r in res]),
                    torch.cat([r[2].float() for r in res])
                )
                q.put(DataLoader(ds, batch_size=BS, shuffle=True, pin_memory=True))

    # 后台开启不阻塞的生产线程
    Thread(target=producer, daemon=True).start()

    # 永不停止地输出 DataLoader
    while True:
        yield q.get()

# --- 极简使用方式 ---
if __name__ == "__main__":
    for loader in get_data():
        # 这里就是你训练模型的逻辑
        for states, actions, values in loader:
            # model(states)...
            pass
        print("✅ 预加载的 4 个文件已练完，无缝切换下一组...")

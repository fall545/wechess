import gc
import numpy as np
from tqdm import tqdm
import zstandard as zstd
import chess.pgn
import io
from torch.utils.data import IterableDataset
from chess_utils import ChessState,MoveEncoderDecoder

import chess

class SLDataset(IterableDataset):
    def __init__(self, pgn_zst_path, history_num=5):
        self.pgn_zst_path = pgn_zst_path
        self.history_num = history_num

    def __iter__(self):
        # 在 __iter__ 循环内部

        pbar = tqdm(unit=" games", desc="Parsing PGN")
        with open(self.pgn_zst_path, 'rb') as f:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(f) as reader:
                text_stream = io.TextIOWrapper(reader, encoding='utf-8')
                
                while True:
                    
                    game = chess.pgn.read_game(text_stream)
                    if game is None: break

                    # 提取 Elo (处理缺失情况，默认为 0)
                    white_elo = int(game.headers.get("WhiteElo", 0) or 0)
                    black_elo = int(game.headers.get("BlackElo", 0) or 0)

                    # 筛选门槛：要求双方都必须高于 2000 (或者根据你的需求改)
                    if white_elo < 2000 or black_elo < 2000:
                        continue 

                    pbar.update(1)
                    # 1. 解析胜负 (提取结局并使用软标签保护 Tanh)
                    res = game.headers.get("Result")
                    if res == "1-0": winner = chess.WHITE
                    elif res == "0-1": winner = chess.BLACK
                    elif res == "1/2-1/2": winner = None
                    else: continue # 未知结果直接丢弃

                    # 2. 初始化状态管理器
                    board = game.board()
                    state_mgr = ChessState(self.history_num)
                    state_mgr(board) # 压入最初始的排兵布阵
                    
                    # 3. 遍历对局产生样本
                    for move in game.mainline_moves():
                        # 获取当前视角下的 State
                        state_state = state_mgr.get_state()
                        
                        # 获取动作的索引 (假设你定义好了这个方法)
                        action_idx = MoveEncoderDecoder.to_idx(move, board.turn)
                        
                        # 计算 Value: 站在当前走棋方的视角，赢了是 0.95，输了是 -0.95
                        if winner is None:
                            target_val = 0.0
                        else:
                            target_val = 0.95 if board.turn == winner else -0.95
                            
                        yield state_state, action_idx, target_val
                        
                        # 在棋盘上真实走一步，并让管理器记录
                        board.push(move)
                        state_mgr(board) 


def preprocess_and_save(pgn_path, path):
    """
    将 PGN 数据预处理并转化为二进制保存，避免下次重复解析
    """
    dataset = SLDataset(pgn_path, history_num=5)
    
    states, actions, values = [], [], []
    
    print("Starting Preprocessing...")
    # 遍历 Dataset 获取所有样本
    for i,( s, a, v) in enumerate(dataset):
        states.append(s)
        actions.append(a)
        values.append(v)

        if i%1200000==0 and i!=0:
            save_path=path+f"_{i}"
            print("Saving to disk...")
            np.savez_compressed(
                save_path, 
                states=np.array(states, dtype=np.int8), # 棋盘状态通常很小，用 int8 节省空间
                actions=np.array(actions, dtype=np.int32),
                values=np.array(values, dtype=np.float32)
            )
            states, actions, values = [], [], [] 
            gc.collect()
            print(f"Done! Saved to {save_path}")

# --- 下次训练时直接读取 ---
def load_preprocessed_data(save_path):
    data = np.load(save_path)
    return data['states'], data['actions'], data['values']

preprocess_and_save('data/lichess_db_standard_rated_2016-03.pgn.zst','data/processed/')


import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# 1. 加载数据
data = np.load('data/processed/_1200000.npz')

# 2. 转换为 Tensor (注意：从 numpy 转 tensor 建议显式指定类型)
# states 建议用 float32 (如果你的模型输入需要 float)，actions 用 long (用于交叉熵)
states  = torch.from_numpy(data['states']).float()
actions = torch.from_numpy(data['actions']).long()
values  = torch.from_numpy(data['values']).float()

# 3. 封装进 TensorDataset
dataset = TensorDataset(states, actions, values)

# 4. 放入 DataLoader
dataloader = DataLoader(dataset, batch_size=512, shuffle=True)

# 使用示例
for batch_states, batch_actions, batch_values in dataloader:
    # 你的训练逻辑
    pass

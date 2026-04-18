from chess import Move
import torch.nn as nn
import torch
import chess
import numpy as np
from chess_utils import MoveEncoderDecoder, ChessState
    

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")
import math

# class MCTSNode:
#     def __init__(self, prior_prob):
#         self.visit_count = 0
#         self.total_value = 0.0
#         self.prior_prob = prior_prob
#         self.children = {} # move_idx -> MCTSNode

#     @property
#     def q_value(self):
#         if self.visit_count == 0:
#             return 0.0
#         return self.total_value / self.visit_count

#     def ucb_score(self, parent_visit_count, c_puct=1.5):
#         # PUCT (Predictor + UCB) 公式
#         pb_c = c_puct * self.prior_prob * math.sqrt(parent_visit_count) / (self.visit_count + 1)
#         return self.q_value + pb_c

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, stride=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity  # 残差连接：核心所在
        return self.relu(out)

class MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, out_channels)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class ChessNet(nn.Module):
    def __init__(self, history_num=5, hidden_channels=256, num_res_blocks=14, hidden_mlp=512):
        super().__init__()
        self.history_num = history_num

        # --- 共享骨干网络 (Shared Backbone) ---
        backbone_layers = [
            nn.Conv2d(13 * history_num, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_res_blocks):
            backbone_layers.append(ResBlock(hidden_channels))
        self.shared_backbone = nn.Sequential(*backbone_layers)

        # --- Actor 头 (Policy Head) ---
        self.actor_head = nn.Sequential(
            nn.Conv2d(hidden_channels, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 73, kernel_size=1),
        )

        # --- Critic 头 (Value Head) ---
        self.critic_head = nn.Sequential(
        nn.Conv2d(hidden_channels, 32, kernel_size=1), # 增加通道数，保留更多特征
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, hidden_mlp), # MLP 第一层增加宽度
        nn.ReLU(inplace=True),
        nn.Linear(hidden_mlp, 1),
        nn.Tanh(),
)


    def forward(self, x, board:chess.Board=None, mask:torch.Tensor=None,
                istraining:bool=False, action_idx:int=None, inference_level:int=3,
                top_k:int=7,ispretraining=False):
        """
        rollout 时传 board → 自动算 mask
        train  时传 mask  → 直接用存好的 mask
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
        features = self.shared_backbone(x)

        policy_logits = self.actor_head(features)          # [B, 73, 8, 8]
        value = self.critic_head(features)                  # [B, 1]
        logits_flat = policy_logits.view(x.size(0), -1)  

        if ispretraining:
            return logits_flat,value.view(-1)

        # --- 构建 mask ---
        if mask is None:
            # rollout 阶段：从 board 算 legal moves mask
            move_color = board.turn
            legal_moves = list(board.legal_moves)
            legal_moves_idx = [MoveEncoderDecoder.to_idx(move, move_color) for move in legal_moves]
            mask = torch.full((73 * 8 * 8,), float('-inf'), device=x.device)
            for idx in legal_moves_idx:
                mask[idx] = 0

        
        legal_logits = logits_flat + mask                    # mask: rollout [4672] 自动广播 / train [B, 4672]

        

        if istraining:
            # legal_logits = torch.clamp(legal_logits, min=-1e6, max=80)
            # action_probs = torch.softmax(legal_logits, dim=-1)  # 沿最后一维 softmax
            # dist = torch.distributions.Categorical(action_probs)
            dist = torch.distributions.Categorical(logits=legal_logits)

            if action_idx is None:
                # rollout: 采样动作（单样本）
                sampled = dist.sample()
                logp = dist.log_prob(sampled)
                return logp, value.squeeze(-1), sampled.item(), mask
            else:
                # train: 用已有 action 算 new_logp（batch）
                logp = dist.log_prob(action_idx)
                return logp, value.squeeze(-1)
        else:
            #greedy choice
            if inference_level == 0:
                flat_idx = torch.argmax(legal_logits, dim=-1).squeeze().item()
                return flat_idx
            # encourage exploration: 0.7*softmax(logits) + 0.3*uniform，用 logits 采样不显式 softmax
            elif inference_level == 1:
                mix_alpha = 0.3
                if torch.rand(1, device=legal_logits.device).item() < mix_alpha:
                    legal_mask = legal_logits > -1e9
                    legal_idx = torch.where(legal_mask.squeeze(0))[0]
                    return legal_idx[torch.randint(legal_idx.size(0), (1,), device=legal_logits.device)].item()
                dist = torch.distributions.Categorical(logits=legal_logits)
                return dist.sample().squeeze().item()
            #greedy sampling
            elif inference_level == 2:
                # legal_logits = torch.clamp(legal_logits, max=80)
                # action_probs = torch.softmax(legal_logits, dim=-1)
                dist = torch.distributions.Categorical(logits=legal_logits)
                return dist.sample().squeeze().item()
            # top k + value：子局面为「对方轮走」，评估对方 value 取最小
            elif inference_level == 3:
                pass
                # move_color = board.turn
                # legal_moves_list = list(board.legal_moves)
                # num_legal = len(legal_moves_list)
                # if num_legal == 0:
                #     return None
                    
                # # 修复1: K 值不再超过实际合法步数
                # k = min(top_k, num_legal)
                # _, top_indices = torch.topk(legal_logits, k=k, dim=-1)
                
                # # 准备历史记录
                # b = board.copy()
                # hist = []
                # for _ in range(self.history_num - 1):
                #     hist.append(b.copy())
                #     if not b.move_stack:
                #         break
                #     b.pop()
                # base_boards = list(reversed(hist))
                
                # child_tensors, child_indices = [], []
                # for i in range(k):
                #     idx = top_indices[0, i].item()
                #     move = MoveEncoderDecoder.decode_move(idx, move_color, board)
                    
                #     # 此时取出的通常都是合法步，但以防万一保留检查
                #     if move not in board.legal_moves:
                #         continue
                        
                #     board.push(move)
                #     # 修复2: 统一视角，使用自身模型推演子局面
                #     child_state = Chess_state(history_num=self.history_num)
                #     for pb in base_boards:
                #         child_state.add_history(pb)
                #     child_state.add_history(board)
                #     arr = child_state.construct_state()
                #     board.pop()
                    
                #     t = torch.from_numpy(arr).to(DEVICE, non_blocking=True)
                #     child_tensors.append(t.unsqueeze(0))
                #     child_indices.append(idx)
                    
                # if not child_tensors:
                #     return top_indices[0, 0].item()
                    
                # x_batch = torch.cat(child_tensors, dim=0)
                # with torch.inference_mode():
                #     feat = self.shared_backbone(x_batch)
                #     vals = self.critic_head(feat).squeeze(-1)
                    
                # # 修复3: 找最大的 Value，即最大化我方胜率（让对手最难受）
                # best_i = torch.argmax(vals).item()
                # return child_indices[best_i]
            # ==========================================
            # inference_level == 4: 轻量级 MCTS (AlphaZero 风格)
            # ==========================================
            elif inference_level == 4:
                pass
            #     # # 获取根节点的策略概率
            #     move_color = board.turn
            #     policy_probs = torch.softmax(legal_logits, dim=-1).squeeze(0).cpu().numpy()
            #     legal_moves_list = list[Move](board.legal_moves)
                
            #     if not legal_moves_list:
            #         return None

            #     root = MCTSNode(prior_prob=1.0)
                
            #     # 初始化根节点的子节点
            #     for move in legal_moves_list:
            #         idx = MoveEncoderDecoder.to_idx(move, move_color)
            #         root.children[idx] = MCTSNode(prior_prob=policy_probs[idx])

            #     # 开始 MCTS 模拟循环
            #     mcts_sims=50
            #     for _ in range(mcts_sims):
            #         node = root
            #         sim_board = board.copy()
            #         search_path = [node]
                    
            #         # 1. Selection: 根据 PUCT 分数选择路径，直到走到叶子节点
            #         while node.children:
            #             best_score = float('-inf')
            #             best_action = None
            #             best_child = None
                        
            #             for action, child in node.children.items():
            #                 score = child.ucb_score(node.visit_count)
            #                 if score > best_score:
            #                     best_score = score
            #                     best_action = action
            #                     best_child = child
                                
            #             action_move = MoveEncoderDecoder.decode_move(best_action, sim_board.turn, sim_board)
            #             sim_board.push(action_move)
            #             node = best_child
            #             search_path.append(node)
                        
            #         # 2. Evaluation & Expansion: 评估叶子节点并展开
            #         # 构造叶子节点的状态张量
            #         leaf_state = Chess_state(history_num=self.history_num)
            #         # (此处简写了历史构造逻辑，真实情况需补充 base_boards 历史)
            #         leaf_state.add_history(sim_board) 
            #         arr = leaf_state.construct_state()
            #         t = torch.from_numpy(arr).to(DEVICE).unsqueeze(0)
                    
            #         with torch.inference_mode():
            #             feat = self.shared_backbone(t)
            #             leaf_policy = self.actor_head(feat).view(1, -1)
            #             leaf_value = self.critic_head(feat).item()
                        
            #         # 如果游戏未结束，则展开子节点
            #         if sim_board.legal_moves:
            #             # 算 mask
            #             leaf_legal_moves = list(sim_board.legal_moves)
            #             leaf_legal_idx = [MoveEncoderDecoder.to_idx(m, sim_board.turn) for m in leaf_legal_moves]
            #             leaf_mask = torch.full((73 * 8 * 8,), float('-inf'), device=DEVICE)
            #             for idx in leaf_legal_idx:
            #                 leaf_mask[idx] = 0
                            
            #             leaf_policy = leaf_policy + leaf_mask
            #             leaf_probs = torch.softmax(leaf_policy, dim=-1).squeeze(0).cpu().numpy()
                        
            #             for idx in leaf_legal_idx:
            #                 node.children[idx] = MCTSNode(prior_prob=leaf_probs[idx])
                            
            #         # 3. Backpropagation: 向上回传 Value
            #         # 注意：如果是回合制，且视角反转，这里 value 需要取反 (-leaf_value)。
            #         # 但假设你的网络永远输出 self.color 的胜率，则直接回传。
            #         for p_node in search_path:
            #             p_node.visit_count += 1
            #             p_node.total_value += leaf_value
                
            #     # 4. 选择实际要走的一步（根据访问次数最多的节点）
            #     best_action = max(root.children.items(), key=lambda item: item[1].visit_count)[0]
            #     return best_action
            

    def check_if_legal(self,move:chess.Move,board:chess.Board):
        return move in board.legal_moves

    def to_policy(self,output):
        
        output = torch.sigmoid(output)
        return torch.softmax(output, dim=1)


# ============================================================
#  保存 checkpoint
# ============================================================
def save_checkpoint(model, optimizer, epoch, path="saved/checkpoint.pt", global_step=0, phase=None):
    payload = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'global_step': global_step,
    }
    if phase is not None:
        payload['phase'] = phase
    torch.save(payload, path)
    print(f"Checkpoint saved → {path}  (epoch {epoch}, step {global_step})")


# ============================================================
#  加载 checkpoint（如果文件存在就恢复，不存在就从头开始）
# ============================================================
def load_checkpoint(model, optimizer, path="saved/checkpoint.pt"):
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        global_step = ckpt.get('global_step', 0)
        phase = ckpt.get('phase', None)
        print(f"Checkpoint loaded ← {path}  (resuming from epoch {start_epoch}, step {global_step})")
        return start_epoch, global_step, phase
    except FileNotFoundError:
        print(f"No checkpoint at {path}, starting with fresh model.")
        return 0, 0, None

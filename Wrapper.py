from sys import maxsize
import chess
import chess.svg
import time
from enum import Enum
import numpy as np
import torch
from torch.utils.data._utils import pin_memory
from tqdm import tqdm

# from torch.nn.modules import loss

from chess_utils import ChessState,MoveEncoderDecoder
from model import ChessNet
from IPython.display import display, clear_output

from players import RandomPlayerWrapper,StockfishPlayerWrapper,PlayerWrapper
# class enum_role(Enum):
#     WHITE = "white"
#     BLACK = "black"






        

piece_values={
            chess.PAWN: 0.01,
            chess.KNIGHT: 0.03,
            chess.BISHOP: 0.03,
            chess.ROOK: 0.05,
            chess.QUEEN: 0.09,
            'position_value':0,
            'penal_value':0,
            'ischeck':0,
            'win':0.8,
            'loss':-0.4,
            'none':-0.8,
        }

# piece_values={
#             chess.PAWN: 0,
#             chess.KNIGHT: 0,
#             chess.BISHOP: 0,
#             chess.ROOK: 0,
#             chess.QUEEN: 0,
#             'position_value':0,
#             'penal_value':0,
#             'ischeck':0,
#             'win':0.8,
#             'loss':-0.8,
#             'none':-0.4,
#         }
    
# piece_values={
#             chess.PAWN: 0,
#             chess.KNIGHT: 0,
#             chess.BISHOP: 0,
#             chess.ROOK: 0,
#             chess.QUEEN: 0,
#             'position_value':0,
#             'penal_value':0,
#             'ischeck':0,
#             'win':0.8,
#             'loss':-0.8,
#             'none':-0.8,
#         }


class ChessWrapper:
    def __init__(self,player1: PlayerWrapper,player2: PlayerWrapper,device='cuda') -> None:
        self.board = chess.Board()
        self.white_player = player1
        self.black_player = player2
        self.state=ChessState()
        self.device=device

    def play(self) -> None:
        state=torch.from_numpy(self.state(self.board)).to(self.device)
        if self.board.turn == chess.WHITE:
            move = self.white_player.policy(self.board,state)
        else:
            move = self.black_player.policy(self.board,state)
        self.board.push(move)
        return move

    def _play(self) -> None:
        state=torch.from_numpy(self.state(self.board))
        if self.board.turn == chess.WHITE:
            move = self.white_player.policy(self.board,state)
        else:
            move = self.black_player.policy(self.board,state)
        self.board.push(move)
        return move

    def chess_loop(self, max_rolls: int = 10):
        results = []
        for roll in tqdm(range(max_rolls)):
            self.board = chess.Board()
            steps = 0
            while not self.board.is_game_over():
                self.play()
                steps += 1
            outcome = self.board.outcome()
            results.append({"steps": steps, "winner": outcome.winner if outcome else None})
            # print(f"Roll {roll + 1}: {steps} steps, winner: {outcome.winner if outcome else None}")
        return results
        
    def chess_show_svg(self):
        self.board = chess.Board()
        steps = 0
        while not self.board.is_game_over():
            clear_output(wait=True)
            self.show_board(True)
            # print(f"step: {steps}})
            # user_input = input(f"按下回车键(Enter)继续下一步，或输入 q 退出\n{steps}步:")
            # if user_input.lower() == 'q':
            #     break
            time.sleep(0.5)
            move = self._play()
            # print(f"move: {move}")
            steps += 1
        clear_output(wait=True)
        self.show_board(True)
        outcome = self.board.outcome()
        print(f"steps: {steps}, winner: {outcome.winner if outcome else None}")

    def chess_show(self):
        self.board = chess.Board()
        steps = 0
        while not self.board.is_game_over():
            self.show_board(False)
            # user_input = input(f"按下回车键(Enter)继续下一步，或输入 q 退出\n{steps}步:")

            # if user_input.lower() == 'q':
            #     break
            time.sleep(0.5)
            
            move = self.play()
            print(f"move: {move}")
            steps += 1
        outcome = self.board.outcome()
        print(f"steps: {steps}, winner: {outcome.winner if outcome else None}")
    

    def show_board(self,svg):
        if svg:
            svg = chess.svg.board(self.board, size=350, coordinates=True)
            display(svg)
        else:
            # print(self.board.unicode(borders=True))
            print(self.board)
    







class ChessEnv:
    def __init__(self,AI: ChessNet,type:str,isfirst) -> None:
        self.board = chess.Board()
        self.trainer = AI
        self.trainee : PlayerWrapper
        if type=="self":
            pass
        elif type == "random":
            self.trainee=RandomPlayerWrapper()
        elif type== "stockfish":
            self.trainee=StockfishPlayerWrapper()

        self.trainer_state = Chess_state()
        self.piece_values = piece_values
        # 中心格坐标
        self.center_squares = [chess.D4, chess.E4, chess.D5, chess.E5]
        self.isfirst=isfirst

    def reset(self) -> None:
        self.board = chess.Board()
        self.trainer_state.reset()
        self.trainee.chess_state.reset()

    def step(self, action_idx: int) -> float:
        # --- 0. 预处理：获取动作前的信息 ---
        move = MoveEncoderDecoder.decode_move(action_idx,self.board.turn, self.board)
        is_capture = self.board.is_capture(move)

        captured_piece_type = None
        if is_capture:
            # 如果是吃子，获取被吃掉的棋子类型
            captured_piece = self.board.piece_at(move.to_square)
            if captured_piece:
                captured_piece_type = captured_piece.piece_type
            elif self.board.is_en_passant(move): # 处理过路兵
                captured_piece_type = chess.PAWN

        # --- 执行动作 ---
        self.board.push(move)
        reward = 0.0

        # --- 1. 终盘奖励 (最权重) ---
        if self.board.is_game_over():
            outcome = self.board.outcome()
            if outcome.winner == (not self.board.turn): # 注意：push后board.turn已切换
                return self.piece_values.get('win', 0)  # 赢了！
            elif outcome.winner is None:
                return self.piece_values.get('none', 0)  # 和棋
            else:
                return self.piece_values.get('loss', 0) # 输了

        # --- 2. 进攻奖励 (Check) ---
        if self.board.is_check():
            reward += self.piece_values.get('ischeck', 0)

        # --- 3. 物质奖励 (Capture) ---
        if captured_piece_type:
            reward += self.piece_values.get(captured_piece_type, 0)

        # --- 4. 位置奖励 (Center Control) ---
        # 如果棋子停在中心格，给予微量奖励
        if move.to_square in self.center_squares:
            reward += self.piece_values.get('position_value', 0)

        # --- 5. 惩罚项 (可选) ---
        # 每一手棋给一个极小的负值 (-0.01)，鼓励 AI 尽快结束战斗，防止长考不出手
        reward +=self.piece_values.get('penal_value', 0)
        
        move=self.trainee.policy(self.board)
        self.board.push(move)

        # 对手落子后也可能终局（我们输或和）
        if self.board.is_game_over():
            outcome = self.board.outcome()
            if outcome.winner is None:
                return self.piece_values.get('none', 0)
            if outcome.winner == (not self.board.turn):
                return self.piece_values.get('loss', 0)
            return self.piece_values.get('win', 0)

        return reward
    def loop(self, max_steps) -> None:
        steps = 0
        # win=[],loss=[],draw=[]
        win=0;loss=0;draw=0
        # 统计 win/draw/loss 时，以“当前 AI 方”胜负为准，而不是以“最后一步走子方”为准
        ai_color = chess.WHITE if self.isfirst else chess.BLACK
        game = {
            'states': [],
            'actions': [],
            'rewards': [],
            'values': [],
            'logps': [],
            'masks': [],
            'isterminals': []
        }
        while steps < max_steps:
            self.reset()
            if not self.isfirst:
                move=self.trainee.policy(self.board)
                self.board.push(move)

            while not self.board.is_game_over() and steps < max_steps:
                state_tensor = self.trainer_state(self.board)
                logp, value, action_idx, mask = self.trainer(state_tensor, board=self.board, istraining=True)
                reward = self.step(action_idx)
                steps += 1

                game['states'].append(state_tensor.detach().cpu())
                game['logps'].append(logp.detach().cpu())
                game['actions'].append(action_idx)
                game['rewards'].append(reward)
                game['masks'].append(mask.detach().cpu())
                
                # 【关键点1】忠实记录这步下完后，棋局是否结束。绝对不要后续修改它！
                game['isterminals'].append(self.board.is_game_over()) 
                game['values'].append(value.squeeze().detach().cpu())

            # --- 一局下完，或者 steps 到了。在这里只统计胜负，不追加 Value ---
            if self.board.is_game_over():
                outcome = self.board.outcome()
                if outcome is not None:
                    if outcome.winner is None:
                        draw += 1
                    elif outcome.winner == ai_color:
                        win += 1
                    else:
                        loss += 1
                        
        # ====== 1024 步总循环结束 ======

        # 【关键点2】此时 rewards 长度刚好是 1024。
        # 我们只在这个长条的最末尾，追加全场唯一的第 1025 个 Value。
        if game['isterminals'][-1]: 
            # 如果最后一步恰好是游戏结束，补 0
            game['values'].append(torch.tensor(0.0, device='cpu'))
        else:
            # 如果最后一步是还没下完被强行截断的，补模型对残局的预测
            with torch.inference_mode():
                last_v = self.trainer(self.trainer_state(self.board), board=self.board, istraining=True)[1].detach().cpu()
                game['values'].append(last_v.squeeze())

        # --- 下面的转换逻辑保持你的原样即可 ---
        game['states']=torch.stack(game['states']).numpy()
        game['logps']=torch.stack(game['logps']).numpy()
        game['masks']=torch.stack(game['masks']).numpy()
        game['actions'] = np.array(game['actions'])
        game['rewards'] = np.array(game['rewards'])
        game['isterminals'] = np.array(game['isterminals']) 
        # 此时 values 刚好是 1025 个
        game['values']=torch.stack(game['values']).numpy()
        
        return game, win, loss, draw
        



            

    def render(self) -> None:
        print(self.board)
        


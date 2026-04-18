import chess
import chess.engine
import random
from model import ChessNet
from chess_utils import MoveEncoderDecoder,ChessState
import torch
from model import DEVICE
from pathlib import Path
from abc import abstractmethod

class PlayerWrapper:
    def __init__(self) -> None:
        self.color=None
    @abstractmethod
    def policy(self,board: chess.Board,x=None) -> chess.Move:
        pass

class RandomPlayerWrapper(PlayerWrapper):
    def __init__(self) -> None:
        super().__init__()
    def policy(self,board: chess.Board,x=None) -> chess.Move:
        return random.choice(list(board.legal_moves))


class AIPlayerWrapper(PlayerWrapper):
    def __init__(self, checkpoint_path="saved2/checkpoint_train.pt", inference_level=1,device='cuda',model=None) -> None:
        super().__init__()
        self.inference_level = inference_level
        if model is not None:
            self.trainer=model
        else:
            self.trainer = ChessNet().to(device) 
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
            # model.load_state_dict(ckpt['model_state_dict'])

            raw_state_dict = ckpt['model_state_dict']
            # 统一去掉 _orig_mod. 前缀，这样无论模型是否编译都能匹配
            clean_state_dict = {k.replace('_orig_mod.', ''): v for k, v in raw_state_dict.items()}
            
            # 关键：对原始模型（未编译的）或编译后的模型去掉前缀加载
            # 如果你用了 torch.compile，直接对 model 加载也会寻找去掉前缀后的 key
            self.trainer.load_state_dict(clean_state_dict)

            self.trainer.eval()

    def policy(self, board: chess.Board,x) -> chess.Move:
        with torch.inference_mode():
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                action_idx = self.trainer.forward(x, board=board, istraining=False,
                                                inference_level=self.inference_level)
        move = MoveEncoderDecoder.decode_move(action_idx, board)
        return move


class StockfishPlayerWrapper(PlayerWrapper):
    """
    用 python-chess 的 chess.engine 接口对接 Stockfish。
    skill_level: 0-20，0 最弱，20 最强
    time_limit:  每步思考时间（秒）
    """
    def __init__(self, stockfish_path="stockfish", skill_level=3, time_limit=0.1) -> None:
        super().__init__()
        self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        self.engine.configure({"Skill Level": skill_level})
        self.time_limit = time_limit

    def policy(self, board: chess.Board,x=None) -> chess.Move:
        result = self.engine.play(board, chess.engine.Limit(time=self.time_limit))
        return result.move

    def close(self):
        self.engine.quit()

class MixPlayerWrapper(PlayerWrapper):
    """
    num 0-10 表示使用stockfish的次数,越大越强
    用 python-chess 的 chess.engine 接口对接 Stockfish。
    skill_level: 0-20，0 最弱，20 最强
    time_limit:  每步思考时间（秒）
    """
    def __init__(self, num,stockfish_path="stockfish", skill_level=3, time_limit=0.1) -> None:
        super().__init__()
        self.engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        self.engine.configure({"Skill Level": skill_level})
        self.time_limit = time_limit
        self.num=num

    def policy(self, board: chess.Board,x=None) -> chess.Move:
        n=random.randint(0,10)
        if n<self.num:
            result = self.engine.play(board, chess.engine.Limit(time=self.time_limit))
            return result.move
        else:
            return random.choice(list(board.legal_moves))

    def close(self):
        self.engine.quit()


class HumanPlayerWrapper(PlayerWrapper):
    def __init__(self) -> None:
        super().__init__()
        self.oracal = StockfishPlayerWrapper(skill_level=20)
    def policy(self,board: chess.Board,x=None) -> chess.Move:
        while True:
            move_str = input("choose your move: ").strip()
            if move_str == 'q': # 如果用户直接按回车
                exit()
            if move_str == 'h':
                return self.oracal.policy(board)
            try:
                # 1. 将字符串解析为 chess.Move 对象
                move = chess.Move.from_uci(move_str)
                
                
                # 2. 检查这个动作在当前局面下是否合法
                if move in board.legal_moves:
                    return move
                else:
                    print(f"warning: '{move_str}' move illegal")
            except ValueError:
                # 如果输入了乱码或者格式不对（比如 "hello"），from_uci 会抛出 ValueError
                print("format error! please input the correct format, like e7e6.")

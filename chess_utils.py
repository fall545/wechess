import chess
import numpy as np
import torch


class MoveEncoderDecoder:
    directions = [
        (1, 0), (1, 1), (0, 1), (-1, 1),
        (-1, 0), (-1, -1), (0, -1), (1, -1)
    ]
    knight_moves = [
        (2, 1), (1, 2), (-1, 2), (-2, 1),
        (-2, -1), (-1, -2), (1, -2), (2, -1)
    ]
    # def to_move(self,plane:int,row:int,col:int,color:chess.Color)->chess.Move:
    #     idx=(plane*64)+(row*8)+col
    #     return self.decode_move(idx,color)
    
    @staticmethod
    def to_idx(move: chess.Move, color: chess.Color)->int:
        plane,row,col=MoveEncoderDecoder.encode_move(move,color)
        return (plane*64)+(row*8)+col
    @staticmethod
    def encode_move(move: chess.Move, color: chess.Color):
        """
        将 chess.Move 转换为 (plane_idx, row, col)
        color: chess.WHITE 为白方, chess.BLACK 为黑方 (因为棋盘视角通常需要翻转)
        """
        from_square = move.from_square
        to_square = move.to_square
        
        # 获取起点的行列坐标
        from_row, from_col = divmod(from_square, 8)
        to_row, to_col = divmod(to_square, 8)

        # 如果是黑方走棋，通常需要进行“视角翻转”来让模型统一学习
        # 这里假设模型永远以“当前行动方”为视角（白方视角）
        if color == chess.BLACK:
            from_row, from_col = 7 - from_row, from_col
            to_row, to_col = 7 - to_row, to_col

        dy = to_row - from_row
        dx = to_col - from_col
        
        # --- 逻辑 A: 兵的特殊升变 (最后 9 个通道) ---
        if move.promotion and move.promotion in [chess.BISHOP, chess.KNIGHT, chess.ROOK]:
            # 升变为皇后已包含在普通移动中，这里只处理 象、马、车
            # 方向：左斜吃子(-1)、直走(0)、右斜吃子(1)
            direction_idx = dx + 1 # 映射到 0, 1, 2
            # 棋子类型：象=0, 马=1, 车=2
            piece_idx = {chess.BISHOP: 0, chess.KNIGHT: 1, chess.ROOK: 2}[move.promotion]
            plane_idx = 64 + (direction_idx * 3) + piece_idx
            return plane_idx, from_row, from_col

        # --- 逻辑 B: 马的移动 (56-63 通道) ---
        if (dy, dx) in MoveEncoderDecoder.knight_moves:
            plane_idx = 56 + MoveEncoderDecoder.knight_moves.index((dy, dx))
            return plane_idx, from_row, from_col

        # --- 逻辑 C: 皇后式移动 (0-55 通道) ---
        for dir_idx, (step_y, step_x) in enumerate(MoveEncoderDecoder.directions):
            # 检查移动是否符合该方向
            for distance in range(1, 8):
                if dy == step_y * distance and dx == step_x * distance:
                    plane_idx = dir_idx * 7 + (distance - 1)
                    return plane_idx, from_row, from_col
        
        raise ValueError(f"无法编码动作: {move}")

    @staticmethod
    def decode_move(idx: int, board: chess.Board) -> chess.Move:
        """
        idx: 0-4671 的整数
        color: 当前行动方的颜色
        board: 可选，传入时自动补全皇后升变标记
        """
        color=board.turn
        # 1. 拆解一维索引
        plane_idx = idx // 64
        square_idx = idx % 64
        from_row, from_col = divmod(square_idx, 8)
        
        # 定义原始的起点 (如果黑方视角曾翻转，这里要翻回去)
        orig_from_row = 7 - from_row if color == chess.BLACK else from_row
        from_square = chess.square(from_col, orig_from_row)

        move = None

        # --- 逻辑 A: 皇后式移动 (0-55) ---
        if 0 <= plane_idx < 56:
            dir_idx = plane_idx // 7
            distance = (plane_idx % 7) + 1
            dy, dx = MoveEncoderDecoder.directions[dir_idx]
            
            to_row = from_row + dy * distance
            to_col = from_col + dx * distance
            
            # 视角翻转处理
            orig_to_row = 7 - to_row if color == chess.BLACK else to_row
            to_square = chess.square(to_col, orig_to_row)
            move = chess.Move(from_square, to_square)

        # --- 逻辑 B: 马的移动 (56-63) ---
        elif 56 <= plane_idx < 64:
            dy, dx = MoveEncoderDecoder.knight_moves[plane_idx - 56]
            to_row = from_row + dy
            to_col = from_col + dx
            
            orig_to_row = 7 - to_row if color == chess.BLACK else to_row
            to_square = chess.square(to_col, orig_to_row)
            move = chess.Move(from_square, to_square)

        # --- 逻辑 C: 兵的升变 (64-72) ---
        elif 64 <= plane_idx < 73:
            rel_idx = plane_idx - 64
            direction_idx = rel_idx // 3  # 0:左斜, 1:直, 2:右斜
            piece_idx = rel_idx % 3       # 0:象, 1:马, 2:车
            
            dx = direction_idx - 1
            dy = 1 # 升变永远是向前进一格
            
            to_row = from_row + dy
            to_col = from_col + dx
            
            orig_to_row = 7 - to_row if color == chess.BLACK else to_row
            to_square = chess.square(to_col, orig_to_row)
            
            promotion_piece = [chess.BISHOP, chess.KNIGHT, chess.ROOK][piece_idx]
            move = chess.Move(from_square, to_square, promotion=promotion_piece)

        # 皇后升变修正：编码时皇后升变走的是普通通道，解码时需要补 promotion
        if board is not None and move is not None and move.promotion is None:
            piece = board.piece_at(move.from_square)
            if piece and piece.piece_type == chess.PAWN and chess.square_rank(move.to_square) in (0, 7):
                move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)

        return move



import numpy as np
import torch
import chess

class ChessState:
    def __init__(self, history_num=5):
        self.history_num = history_num
        self.boards = []  # 存的是真实棋盘副本，而非写死的矩阵

    def reset(self):
        self.boards.clear()

    def __call__(self, board: chess.Board):
        """
        实时对战核心：推入新局面，并立刻返回 Tensor
        """
        self.boards.append(board.copy())
        if len(self.boards) > self.history_num:
            self.boards.pop(0)
        return self.get_state()

    def get_state(self):
        """
        自动以 self.boards[-1] (当前将要行动的一方) 为第一视角，生成完整历史 Tensor
        """
        if not self.boards:
            return torch.zeros((13 * self.history_num, 8, 8), dtype=torch.float32)

        # 锁定“主角视角”
        perspective = self.boards[-1].turn 
        flip = (perspective == chess.BLACK)

        # 如果历史不足，用全 0 矩阵在前面占位补齐
        tensors = [np.zeros((13, 8, 8), dtype=np.float32)] * (self.history_num - len(self.boards))

        # 统一把过去 N 步的棋盘，按照当前主角的视角转换
        for b in self.boards:
            tensor = np.zeros((13, 8, 8), dtype=np.float32)

            for p_type in chess.PIECE_TYPES:
                # 渲染主角的棋子 (Channel 0-5)
                for sq in b.pieces(p_type, perspective):
                    r, c = divmod(sq, 8)
                    nr, nc = (7 - r, 7 - c) if flip else (r, c)
                    tensor[p_type - 1, nr, nc] = 1.0
                    
                # 渲染对手的棋子 (Channel 6-11)
                for sq in b.pieces(p_type, not perspective):
                    r, c = divmod(sq, 8)
                    nr, nc = (7 - r, 7 - c) if flip else (r, c)
                    tensor[p_type + 5, nr, nc] = 1.0

            # Channel 12: 如果历史中的这步棋是主角走的，设为 1
            if b.turn == perspective:
                tensor[12, :, :] = 1.0

            tensors.append(tensor)

        state_arr = np.concatenate(tensors, axis=0) # [13*history, 8, 8]
        return state_arr

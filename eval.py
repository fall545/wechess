
import chess
from Wrapper import ChessWrapper
from players import AIPlayerWrapper, StockfishPlayerWrapper

EVAL_SKILLS = [2]

def eval_simple(white_player,black_player,skill_level=0, rounds=10,device='cuda'):
    """评估单个 skill_level，返回胜率。可传入 model 避免从磁盘加载。"""


    wrapper = ChessWrapper(white_player, black_player,device=device)
    results = wrapper.chess_loop(max_rolls=rounds)
    # print(results)
    
    return results


def eval_ai(skill_level=0, rounds=10, checkpoint_path=None):
    """评估单个 skill_level，返回胜率。checkpoint_path 为空时使用 AIPlayerWrapper 默认路径。"""
    kwargs = {"color": chess.WHITE, "inference_level": 3}
    if checkpoint_path is not None:
        kwargs["checkpoint_path"] = checkpoint_path
    ai = AIPlayerWrapper(**kwargs)

    stockfish = StockfishPlayerWrapper(skill_level=skill_level)

    wrapper = ChessWrapper(ai, stockfish)
    results = wrapper.chess_loop(max_rolls=rounds)

    stockfish.close()
    # print(results)
    wins = sum(1 for r in results if r["winner"] == chess.WHITE)
    return wins / len(results),sum(r["steps"] for r in results) / len(results)


def eval_ai_all(rounds=10, checkpoint_path=None):
    results = {}
    for skill_level in EVAL_SKILLS:
        win_rate,total_step = eval_ai(skill_level=skill_level, rounds=rounds, checkpoint_path=checkpoint_path)
        results[skill_level] = win_rate,total_step
        print(f"  [Eval] Stockfish skill={skill_level}  Win Rate: {win_rate:.1%}")
    return results


        

if __name__ == "__main__":
    eval_ai_all()
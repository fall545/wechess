import random
from Wrapper import ChessWrapper,ChessEnv
from players import RandomPlayerWrapper,AIPlayerWrapper,StockfishPlayerWrapper
from Trajectory import Trajectory
from eval import eval_simple
import chess

ai_player = AIPlayerWrapper(inference_level=2,device='cpu')
# opp_player = AIPlayerWrapper(color=chess.BLACK, inference_level=1)

# opp_player = RandomPlayerWrapper()
opp_player = StockfishPlayerWrapper(skill_level=4)


# black_player = AIPlayerWrapper(inference_level=3)
# white_player = RandomPlayerWrapper()

# wins,total_steps = eval_ai_all(rounds=2)
# print(wins,total_steps)

results = eval_simple(white_player=ai_player, black_player=opp_player,device='cpu')
print(results)

# chess_wrapper = ChessWrapper(white_player, black_player)
# chess_wrapper.chess_show()

# print([trajectory.trajectory[i].Return for i in range(len(trajectory))])





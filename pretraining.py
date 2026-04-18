import os
from pickle import NONE
from typing import Any
import numpy as np
import os
from tqdm import tqdm
from model import ChessNet

from players import RandomPlayerWrapper,AIPlayerWrapper,StockfishPlayerWrapper
from eval import eval_simple
import chess
import gc

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from loader import get_data

# 代码最顶部
# os.environ["TORCH_COMPILE_CACHE"] = "~/.torch_cache"
# os.environ["TORCHINDUCTOR_CACHE_DIR"] = "~/.torch_cache"
# os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "32" # 拉满编译线程



tot=30000

st=1e-6
mid=1e-4
ed=5e-5



def get_lr(step, total_step, lr_start, lr_mid, lr_end):
    warmup_steps = int(total_step * 0.05)
    cooldown_start_step = int(total_step * 0.7)
    
    if step < warmup_steps:
        # 线性预热阶段
        return lr_start + (lr_mid - lr_start) * (step / warmup_steps)
    elif step <= cooldown_start_step:
        # 保持阶段
        return lr_mid
    else:
        # 线性衰减阶段
        # 计算在最后 3% 阶段走了多少比例
        # print('decline')
        offset = step - cooldown_start_step
        decay_steps = total_step - cooldown_start_step
        return lr_mid - (lr_mid - lr_end) * (offset / decay_steps)




    

SAVE_DIR = "saved"
RUNS_DIR = "runs"

INTERMEDIA_CHECKPOINT = "inermedia/_{}.pt"
TRAIN_CHECKPOINT = f"{SAVE_DIR}/checkpoint_train.pt"
FINAL_CHECKPOINT = f"{SAVE_DIR}/checkpoint_final.pt"
TB_LOG_DIR = f"{RUNS_DIR}/chess_ppo"


# ai_player = AIPlayerWrapper(color=chess.BLACK, inference_level=3)

stockfish = StockfishPlayerWrapper(skill_level=0)
opp_player = RandomPlayerWrapper()

def train_sl_model():
    # 初始化你的模型，放到 GPU
    model = ChessNet(history_num=5).to('cuda')
    raw_model = model
    model=torch.compile(model,dynamic=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6, weight_decay=1e-4,eps=1e-6)
    ai_player = AIPlayerWrapper(inference_level=2,model=model)




    epochs=100000
    step=0
    if os.path.exists(TRAIN_CHECKPOINT):
        ckpt = torch.load(TRAIN_CHECKPOINT, map_location='cuda', weights_only=True)
        # model.load_state_dict(ckpt['model_state_dict'])

        raw_state_dict = ckpt['model_state_dict']
        # 统一去掉 _orig_mod. 前缀，这样无论模型是否编译都能匹配
        clean_state_dict = {k.replace('_orig_mod.', ''): v for k, v in raw_state_dict.items()}
        
        # 关键：对原始模型（未编译的）或编译后的模型去掉前缀加载
        # 如果你用了 torch.compile，直接对 model 加载也会寻找去掉前缀后的 key
        raw_model.load_state_dict(clean_state_dict)


        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        step=ckpt['step']
        # epoch=ckpt['epoch']
        # epoch=ckpt['epoch']
        print(f'loaded step: {step}')
    
    writer = SummaryWriter(TB_LOG_DIR)

    model.train()
    # print(f"SL pipeline... datalen:{total_samples}")
    epoch=0

    
    # optimizer.param_groups[0]['lr']=1e-3
    dataloadergen=get_data()

    it=0
    for dataloader in dataloadergen:
        print("start new")
        for states, actions, targets in tqdm(dataloader):
            states = states.to('cuda',non_blocking=True)            # [B, 65, 8, 8]
            actions = actions.to('cuda',non_blocking=True).long()   # [B]
            targets = targets.to('cuda',non_blocking=True).float()  # [B]
            
            
    
            
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                logits_flat,values=model(states,ispretraining=True)
            
                actor_loss = F.cross_entropy(logits_flat, actions)
                critic_loss = F.mse_loss(values, targets)
                loss = actor_loss + 0.2*critic_loss
            
            # 3. 反向传播
            optimizer.zero_grad()
            loss.backward()
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            step+=1
        #log==============================
        # ==================================
        it+=1
        # if step%50==0:
        print("logging")
        optimizer.param_groups[0]['lr']=get_lr(step, tot, st, mid, ed)
        writer.add_scalar("loss/norm",total_norm, step)
        writer.add_scalar("loss/critic", critic_loss.item(), step)
        writer.add_scalar("loss/total", loss.item(), step)
        writer.add_scalar("loss/actor", actor_loss.item(), step)
        writer.add_scalar("loss/lr", optimizer.param_groups[0]['lr'], step)
        
        if it%10==0:
            payload = {
            'epoch': epoch,
            'model_state_dict': raw_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'step': step,
            }
            torch.save(payload, INTERMEDIA_CHECKPOINT.format(step))
            print(f"Checkpoint saved → {INTERMEDIA_CHECKPOINT.format(step)}  (epoch {epoch}, step {step})")
        
        # eval=================================
            print("eval model")
            model.eval()
            round=100
            results = eval_simple(white_player=ai_player, black_player=opp_player,rounds=round)

            win=sum([True for r in results if r['winner']==chess.WHITE])
            loss=sum([True for r in results if r['winner']==chess.BLACK])
            draw=sum([True for r in results if r['winner']==None])
            
            mean_step=sum(r['steps'] for r in results)/round
            writer.add_scalar("game/win", win, step)
            writer.add_scalar("game/draw", draw, step)
            writer.add_scalar("game/loss", loss, step)
            writer.add_scalar("game/mean_step", mean_step, step)

            #stockfish
            round=10
            results = eval_simple(white_player=ai_player, black_player=stockfish,rounds=round)

            win=sum([True for r in results if r['winner']==chess.WHITE])
            loss=sum([True for r in results if r['winner']==chess.BLACK])
            draw=sum([True for r in results if r['winner']==None])
            
            mean_step=sum(r['steps'] for r in results)/round
            writer.add_scalar("game_stockfish/win", win, step)
            writer.add_scalar("game_stockfish/draw", draw, step)
            writer.add_scalar("game_stockfish/loss", loss, step)
            writer.add_scalar("game_stockfish/mean_step", mean_step, step)

            # del results

            # 强制清理显存碎片
            gc.collect()
            torch.cuda.empty_cache() 
            model.train()
                
        if step>tot:
            break
        gc.collect()
        torch.cuda.empty_cache() 

    payload = {
                    'epoch': epoch,
                    'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'step': step,
                }
    torch.save(payload, TRAIN_CHECKPOINT)
    print(f"Final Checkpoint saved")          

# 运行它即可启动你的极速列车：
train_sl_model()


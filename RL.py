"""
# --- Public API ---
PPO RL training system with DDP multi-GPU support, multiprocess sampling,
GAE advantage estimation, and TensorBoard logging for chess environment.

Main entry point: train_ppo()
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import torch.multiprocessing as mp
from datetime import datetime

from model import ChessNet
from config import get_config
from Wrapper import ChessEnv


# --- Public API: GAE Computation ---
def compute_gae(rewards: np.ndarray,
                values: np.ndarray,
                dones: np.ndarray,
                gamma: float = 0.99,
                gae_lambda: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Generalized Advantage Estimation (GAE).

    Parameters:
        rewards: np.ndarray - Reward sequence [T]
        values: np.ndarray - Value predictions [T+1], last one is bootstrap
        dones: np.ndarray - Terminal flags [T]
        gamma: float - Discount factor
        gae_lambda: float - GAE lambda parameter

    Returns:
        advantages: np.ndarray - Advantage estimates [T]
        returns: np.ndarray - Value targets [T]

    Errors:
        AssertionError: If array shapes mismatch
    """
    assert len(rewards) == len(dones), "Rewards and dones must match"
    assert len(values) == len(rewards) + 1, "Values must be [T+1]"

    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(len(rewards))):
        if dones[t]:
            delta = rewards[t] - values[t]
            last_gae = delta
        else:
            delta = rewards[t] + gamma * values[t + 1] - values[t]
            last_gae = delta + gamma * gae_lambda * last_gae

        advantages[t] = last_gae

    returns = advantages + values[:-1]
    return advantages, returns


# --- Public API: Sampling Worker ---
def sampling_worker(worker_id: int,
                    num_steps: int,
                    result_queue: mp.Queue,
                    cfg_dict: dict,
                    model_state: dict) -> None:
    """
    Multiprocess sampling worker for parallel rollouts.

    Parameters:
        worker_id: int - Worker process ID
        num_steps: int - Steps to collect per rollout
        result_queue: mp.Queue - Queue to send collected trajectories
        cfg_dict: dict - Configuration dictionary
        model_state: dict - Model state dict for loading

    Returns:
        None - Results pushed to queue as dict

    Errors:
        RuntimeError: If model loading or sampling fails
    """
    # Distribute workers across available GPUs
    device = f'cuda:{worker_id % torch.cuda.device_count()}'

    # Load model for inference
    model = ChessNet(
        history_num=cfg_dict['history_num'],
        hidden_channels=cfg_dict['hidden_channels'],
        num_res_blocks=cfg_dict['num_res_blocks'],
        hidden_mlp=cfg_dict['hidden_mlp']
    ).to(device)

    # Load model weights
    clean_state_dict = {k.replace('module.', ''): v for k, v in model_state.items()}
    model.load_state_dict(clean_state_dict)
    model.eval()

    # Create environments for both colors if needed
    envs = []
    if cfg_dict['both_colors']:
        envs.append(ChessEnv(model, cfg_dict['opponent_type'], isfirst=True))
        envs.append(ChessEnv(model, cfg_dict['opponent_type'], isfirst=False))
    else:
        envs.append(ChessEnv(model, cfg_dict['opponent_type'], isfirst=True))

    # Collect trajectories
    all_data = {
        'states': [], 'actions': [], 'rewards': [],
        'values': [], 'logps': [], 'masks': [], 'isterminals': [],
        'win': 0, 'loss': 0, 'draw': 0
    }

    for env in envs:
        steps_per_env = num_steps // len(envs)
        data, win, loss, draw = env.loop(steps_per_env)

        for k in ['states', 'actions', 'rewards', 'values', 'logps', 'masks', 'isterminals']:
            all_data[k].append(data[k])

        all_data['win'] += win
        all_data['loss'] += loss
        all_data['draw'] += draw

    # Concatenate data from both environments
    for k in ['states', 'actions', 'rewards', 'values', 'logps', 'masks', 'isterminals']:
        all_data[k] = np.concatenate(all_data[k], axis=0)

    result_queue.put(all_data)


# --- Public API: Experience Dataset ---
class RolloutDataset(Dataset):
    """
    Dataset wrapper for PPO rollout data with GAE advantages.

    Parameters:
        states: np.ndarray - State observations
        actions: np.ndarray - Action indices
        old_logps: np.ndarray - Old log probabilities
        advantages: np.ndarray - GAE advantages
        returns: np.ndarray - Value targets
        masks: np.ndarray - Legal action masks
    """
    def __init__(self, states, actions, old_logps, advantages, returns, masks):
        self.states = torch.from_numpy(states).float()
        self.actions = torch.from_numpy(actions).long()
        self.old_logps = torch.from_numpy(old_logps).float()
        self.advantages = torch.from_numpy(advantages).float()
        self.returns = torch.from_numpy(returns).float()
        self.masks = torch.from_numpy(masks).float()

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return {
            'state': self.states[idx],
            'action': self.actions[idx],
            'old_logp': self.old_logps[idx],
            'advantage': self.advantages[idx],
            'return': self.returns[idx],
            'mask': self.masks[idx]
        }


# --- Public API: PPO Loss ---
def compute_ppo_loss(model: nn.Module,
                     batch: Dict[str, torch.Tensor],
                     clip_eps: float = 0.2,
                     value_coef: float = 0.5,
                     entropy_coef: float = 0.01) -> Tuple[torch.Tensor, dict]:
    """
    Compute PPO clipped surrogate loss with value and entropy terms.

    Parameters:
        model: nn.Module - Policy-value network
        batch: Dict - Batch data with states, actions, advantages, returns
        clip_eps: float - PPO clip ratio
        value_coef: float - Value loss weight
        entropy_coef: float - Entropy bonus weight

    Returns:
        total_loss: torch.Tensor - Combined loss
        metrics: dict - Loss components for logging

    Errors:
        RuntimeError: If forward pass fails
    """
    states = batch['state']
    actions = batch['action']
    old_logps = batch['old_logp']
    advantages = batch['advantage']
    returns = batch['return']
    masks = batch['mask']

    # Forward pass
    logits, values = model(states)

    # Apply legal move mask
    legal_logits = logits + masks
    dist = torch.distributions.Categorical(logits=legal_logits)

    # New log probs and entropy
    new_logps = dist.log_prob(actions)
    entropy = dist.entropy().mean()

    # PPO clipped surrogate loss
    ratio = torch.exp(new_logps - old_logps)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # Value loss
    value_loss = nn.functional.mse_loss(values, returns)

    # Total loss
    total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

    metrics = {
        'policy_loss': policy_loss.item(),
        'value_loss': value_loss.item(),
        'entropy': entropy.item(),
        'total_loss': total_loss.item(),
        'ratio_mean': ratio.mean().item(),
        'ratio_std': ratio.std().item(),
        'advantage_mean': advantages.mean().item(),
        'advantage_std': advantages.std().item()
    }

    return total_loss, metrics


# --- Public API: DDP Setup ---
def setup_ddp(rank: int, world_size: int) -> None:
    """
    Initialize distributed training process group.

    Parameters:
        rank: int - Process rank
        world_size: int - Total number of processes

    Returns:
        None

    Errors:
        RuntimeError: If DDP initialization fails
    """
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    """Clean up distributed process group."""
    dist.destroy_process_group()


# --- Public API: Main Training Loop ---
def train_ppo(rank: int, world_size: int) -> None:
    """
    PPO training loop with DDP and multiprocess sampling.

    Parameters:
        rank: int - GPU rank for DDP
        world_size: int - Number of GPUs

    Returns:
        None - Saves checkpoints to disk

    Errors:
        RuntimeError: If training fails

    **Why:** Uses DDP for efficient multi-GPU training and separate CPU workers for sampling
    **How to apply:** Launch with torch.multiprocessing.spawn()
    """
    # Setup DDP
    setup_ddp(rank, world_size)
    device = torch.device(f'cuda:{rank}')
    # --- 在 train_ppo 函数内部，初始化部分 ---
    INTERMEDIA_CHECKPOINT = "intermediaRL/step_{}.pt" # 定义模板

    if rank == 0:
        # 确保文件夹存在
        intermedia_dir = Path("intermediaRL")
        intermedia_dir.mkdir(exist_ok=True, parents=True)
    # Load config
    cfg = get_config()
    import yaml
    with open('config.yaml', 'r') as f:
        full_cfg = yaml.safe_load(f)
    ppo_cfg = full_cfg['ppo']

    # Create model
    model = ChessNet(
        history_num=cfg.history_num,
        hidden_channels=cfg.hidden_channels,
        num_res_blocks=cfg.num_res_blocks,
        hidden_mlp=cfg.hidden_mlp
    ).to(device)

    # Wrap with DDP
    ddp_model = DDP(model, device_ids=[rank])

    # Optimizer
    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=ppo_cfg['learning_rate'])

    # TensorBoard (only rank 0)
    writer = None
    ckpt_dir = None
    if rank == 0:
        log_dir = Path(ppo_cfg['tensorboard_dir']) / datetime.now().strftime('%Y%m%d_%H%M%S')
        writer = SummaryWriter(log_dir)
        ckpt_dir = Path(ppo_cfg['checkpoint_dir'])
        ckpt_dir.mkdir(exist_ok=True, parents=True)
        print(f"TensorBoard logs: {log_dir}")
        print(f"Checkpoints: {ckpt_dir}")

    # Training loop
    global_step = 0
    num_rollouts = ppo_cfg['total_timesteps'] // (ppo_cfg['rollout_steps'] * ppo_cfg['num_workers'])

    # Config dict for workers
    cfg_dict = {
        'history_num': cfg.history_num,
        'hidden_channels': cfg.hidden_channels,
        'num_res_blocks': cfg.num_res_blocks,
        'hidden_mlp': cfg.hidden_mlp,
        'opponent_type': ppo_cfg['opponent_type'],
        'both_colors': ppo_cfg['both_colors']
    }

    for rollout_idx in range(num_rollouts):
        # --- Phase 1: Multiprocess Sampling (only rank 0) ---
        if rank == 0:
            print(f"\n[Rollout {rollout_idx + 1}/{num_rollouts}] Collecting samples...")

            model_state = {k: v.cpu() for k, v in ddp_model.state_dict().items()}

            ctx = mp.get_context('spawn')
            result_queue = ctx.Queue()
            processes = []

            for worker_id in range(ppo_cfg['num_workers']):
                p = ctx.Process(
                    target=sampling_worker,
                    args=(worker_id, ppo_cfg['rollout_steps'], result_queue, cfg_dict, model_state)
                )
                p.start()
                processes.append(p)

            all_samples = []
            for _ in range(ppo_cfg['num_workers']):
                all_samples.append(result_queue.get())

            for p in processes:
                p.join()

            # Aggregate data (fix: handle values T+1 per worker correctly)
            aggregated = {
                'states': [], 'actions': [], 'rewards': [],
                'logps': [], 'masks': [], 'isterminals': []
            }
            values_per_worker = []
            total_win = total_loss = total_draw = 0

            for sample in all_samples:
                for k in aggregated.keys():
                    aggregated[k].append(sample[k])
                values_per_worker.append(sample['values'])
                total_win += sample['win']
                total_loss += sample['loss']
                total_draw += sample['draw']

            for k in aggregated.keys():
                aggregated[k] = np.concatenate(aggregated[k], axis=0)

            # Fix values: each worker has [T+1] values, we need per-segment GAE
            # Compute GAE per worker segment then concatenate
            all_advantages = []
            all_returns = []
            offset = 0
            for i, sample in enumerate(all_samples):
                seg_len = len(sample['rewards'])
                seg_rewards = aggregated['rewards'][offset:offset + seg_len]
                seg_dones = aggregated['isterminals'][offset:offset + seg_len]
                seg_values = values_per_worker[i]  # [T+1] with bootstrap

                seg_adv, seg_ret = compute_gae(
                    seg_rewards, seg_values, seg_dones,
                    ppo_cfg['gamma'], ppo_cfg['gae_lambda']
                )
                all_advantages.append(seg_adv)
                all_returns.append(seg_ret)
                offset += seg_len

            advantages = np.concatenate(all_advantages, axis=0)
            returns = np.concatenate(all_returns, axis=0)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Log sampling metrics
            total_games = total_win + total_loss + total_draw
            winrate = total_win / total_games if total_games > 0 else 0

            writer.add_scalar('Sampling/WinRate', winrate, global_step)
            writer.add_scalar('Sampling/DrawRate', total_draw / total_games if total_games > 0 else 0, global_step)
            writer.add_scalar('Sampling/LossRate', total_loss / total_games if total_games > 0 else 0, global_step)
            writer.add_scalar('Sampling/AvgReward', aggregated['rewards'].mean(), global_step)
            writer.add_scalar('Sampling/AvgValue', np.concatenate([v[:-1] for v in values_per_worker]).mean(), global_step)

            print(f"  Games: {total_games} | Win: {total_win} | Loss: {total_loss} | Draw: {total_draw} | WinRate: {winrate:.3f}")

            # Package data for broadcast to other ranks
            broadcast_data = [
                aggregated['states'],
                aggregated['actions'],
                aggregated['logps'],
                advantages,
                returns,
                aggregated['masks']
            ]
        else:
            broadcast_data = [None] * 6

        # Broadcast dataset from rank 0 to all ranks
        dist.barrier()
        dist.broadcast_object_list(broadcast_data, src=0)

        # All ranks create dataset from broadcast data
        dataset = RolloutDataset(*broadcast_data)

        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
        dataloader = DataLoader(
            dataset,
            batch_size=ppo_cfg['batch_size'],
            sampler=sampler,
            num_workers=2,
            pin_memory=True
        )

        # --- Phase 2: PPO Update (all ranks participate) ---
        for epoch in range(ppo_cfg['num_epochs']):
            sampler.set_epoch(epoch)

            epoch_metrics = {
                'policy_loss': [], 'value_loss': [],
                'entropy': [], 'total_loss': [],
                'ratio_mean': [], 'ratio_std': []
            }

            for batch in dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}

                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss, metrics = compute_ppo_loss(
                        ddp_model,
                        batch,
                        ppo_cfg['clip_epsilon'],
                        ppo_cfg['value_coef'],
                        ppo_cfg['entropy_coef']
                    )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ddp_model.parameters(), ppo_cfg['max_grad_norm'])
                optimizer.step()

                if rank == 0:
                    for k in epoch_metrics.keys():
                        if k in metrics:
                            epoch_metrics[k].append(metrics[k])

            if rank == 0:
                for k, v in epoch_metrics.items():
                    if v:
                        writer.add_scalar(f'Train/{k}', np.mean(v), global_step + epoch)
                print(f"  Epoch {epoch + 1}/{ppo_cfg['num_epochs']} | Loss: {np.mean(epoch_metrics['total_loss']):.4f} | Entropy: {np.mean(epoch_metrics['entropy']):.4f}")

        global_step += ppo_cfg['rollout_steps'] * ppo_cfg['num_workers']

        # Save checkpoint AFTER training
        if rank == 0:
            inter_path = INTERMEDIA_CHECKPOINT.format(global_step)
            torch.save({
                'model_state_dict': ddp_model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'rollout_idx': rollout_idx,
                'global_step': global_step
            }, inter_path)
            print(f"  >>> Intermediate checkpoint saved: {inter_path}")

    # Cleanup
    if rank == 0:
        writer.close()
        print("\n=== Training Complete ===")
    cleanup_ddp()


# --- Entry Point ---
if __name__ == "__main__":
    """
    Launch PPO training with DDP.

    Usage:
        conda activate ml
        python RL.py

    Requirements:
        - config.yaml with ppo section configured
        - Multiple GPUs available (or set world_size=1 for single GPU)
    """
    cfg = get_config()
    import yaml
    with open('config.yaml', 'r') as f:
        full_cfg = yaml.safe_load(f)

    world_size = full_cfg['ppo']['world_size']
    print(f"Starting PPO training with {world_size} GPUs...")

    mp.spawn(
        train_ppo,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )

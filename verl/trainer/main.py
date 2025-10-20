# Adopted from https://github.com/hiyouga/EasyR1. Below is the original copyright:
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import time
import ray
from omegaconf import OmegaConf
import argparse

from ..single_controller.ray import RayWorkerGroup
from ..utils.tokenizer import get_processor, get_tokenizer
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import BatchFunctionRewardManager, SequentialFunctionRewardManager, VLLMJudgeRewardManager, calculate_available_gpus_for_rl
from .config import PPOConfig
from .data_loader import create_dataloader
from .ray_trainer import RayPPOTrainer, ResourcePoolManager, Role

# please make sure main_task is not scheduled on head
@ray.remote(num_cpus=1)
class Runner:
    """A runner for RL training."""

    def run(self, config: PPOConfig):
        # print config
        print(json.dumps(config.to_dict(), indent=2))

        # instantiate tokenizer
        print("init tokenizer")
        tokenizer = get_tokenizer(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
            diffusion=config.trainer.diffusion,
        )
        print("init processor")
        processor = get_processor(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
            num_video_frames=config.worker.rollout.num_video_frames,
            diffusion=config.trainer.diffusion,
        )
        print("init worker classes")
        # define worker classes
        ray_worker_group_cls = RayWorkerGroup
        role_worker_mapping = {
            Role.ActorRolloutRef: ray.remote(FSDPWorker),
            Role.Critic: ray.remote(FSDPWorker),
        }

        pool_ids = [config.trainer.n_gpus_per_node] * config.trainer.nnodes
        
        if config.worker.reward.reward_type == "sequential":
            RewardManager = SequentialFunctionRewardManager
        elif config.worker.reward.reward_type == "batch":
            RewardManager = BatchFunctionRewardManager
        elif config.worker.reward.reward_type == "vllm_judge":
            RewardManager = VLLMJudgeRewardManager
            # Adjust GPU allocation for RL workers
            judge_gpu_count = getattr(config.worker.reward, 'judge_gpu_count', 1)
            total_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
            available_gpus_for_rl = total_gpus - judge_gpu_count
            
            # Calculate the actual GPU distribution for RL workers
            base_gpus_per_node = available_gpus_for_rl // config.trainer.nnodes
            # extra_gpus = available_gpus_for_rl % config.trainer.nnodes
            
            # Create resource pool spec that reserves GPUs for judge
            gpu_distribution = []
            for i in range(config.trainer.nnodes):
                # gpus_for_this_node = base_gpus_per_node + (1 if i < extra_gpus else 0)
                gpus_for_this_node = base_gpus_per_node
                gpu_distribution.append(gpus_for_this_node)
            
            print(f"GPU allocation summary:")
            print(f"  Total GPUs: {total_gpus} ({config.trainer.nnodes} nodes × {config.trainer.n_gpus_per_node} GPUs/node)")
            print(f"  Judge model GPUs: {judge_gpu_count}")
            print(f"  RL workers GPUs: {available_gpus_for_rl} distributed as {gpu_distribution}")
            pool_ids = gpu_distribution
        else:
            raise NotImplementedError(f"Unknown reward type {config.worker.reward.reward_type}.")
        
        global_pool_id = "global_pool"
        
        print(f"using pool_ids: {pool_ids}")
        resource_pool_spec = {
            global_pool_id: pool_ids,
        }
        mapping = {
            Role.ActorRolloutRef: global_pool_id,
            Role.Critic: global_pool_id,
        }
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        RemoteRewardManager = ray.remote(RewardManager).options(num_cpus=config.worker.reward.num_cpus)
        # reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        # val_reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        # val_reward_fn = reward_fn

        train_dataloader, val_dataloader = create_dataloader(config.data, tokenizer, processor)

        print("init trainer")
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            # reward_fn=reward_fn,
            # val_reward_fn=val_reward_fn,
            reward_manager=RemoteRewardManager,
        )
        print("init workers")
        trainer.init_workers()
        print("fit")
        trainer.fit()

def main():
    cli_args = OmegaConf.from_cli()
    default_config = OmegaConf.structured(PPOConfig())

    if hasattr(cli_args, "config"):
        config_path = cli_args.pop("config", None)
        file_config = OmegaConf.load(config_path)
        default_config = OmegaConf.merge(default_config, file_config)

    ppo_config = OmegaConf.merge(default_config, cli_args)
    ppo_config: PPOConfig = OmegaConf.to_object(ppo_config)
    ppo_config.deep_post_init()

    if not ray.is_initialized():
        runtime_env = {
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "WARN",
                "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "PYTHONUNBUFFERED": "1",
            }
        }
        ray.init(runtime_env=runtime_env)

    runner = Runner.remote()
    ray.get(runner.run.remote(ppo_config))

if __name__ == "__main__":
    main()

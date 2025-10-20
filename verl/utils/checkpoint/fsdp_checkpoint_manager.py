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

import os
import json
import ray
from typing import Optional, Union

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import PreTrainedModel, PreTrainedTokenizer, ProcessorMixin
from verl.utils.fsdp_utils import get_fsdp_full_state_dict
from .checkpoint_manager import BaseCheckpointManager
from accelerate import init_empty_weights
from transformers import GenerationConfig, PreTrainedTokenizer, ProcessorMixin

def save_to_mos(local_ckpt):
    ckpt_name = os.path.basename(local_ckpt)
    push_to_mos(
        local_file=local_ckpt,       
        checkpoint_id=ckpt_name,
    )

class FSDPCheckpointManager(BaseCheckpointManager):
    """
    A checkpoint manager that saves and loads
    - model
    - optimizer
    - lr_scheduler
    - extra_states
    in a SPMD way.

    We save
    - sharded model states and optimizer states
    - full lr_scheduler states
    - huggingface tokenizer and config for ckpt merge
    """

    def __init__(
        self,
        model: FSDP,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        processing_class: Union[PreTrainedTokenizer, ProcessorMixin],
    ):
        super().__init__(model, optimizer, lr_scheduler, processing_class)

        self.upload_tasks = []

    def load_checkpoint(self, path: Optional[str] = None):
        if path is None:
            return

        # every rank download its own checkpoint
        model_path = os.path.join(path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
        optim_path = os.path.join(path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
        extra_path = os.path.join(path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")
        print(f"[rank-{self.rank}]: Loading model from {os.path.abspath(model_path)}.")
        print(f"[rank-{self.rank}]: Loading optimizer from {os.path.abspath(optim_path)}.")
        print(f"[rank-{self.rank}]: Loading extra_state from {os.path.abspath(extra_path)}.")
        model_state_dict = torch.load(model_path, weights_only=False)
        optim_state_dict = torch.load(optim_path, weights_only=False)
        extra_state_dict = torch.load(extra_path, weights_only=False)

        state_dict_options = StateDictOptions(cpu_offload=True)
        set_state_dict(
            model=self.model,
            optimizers=self.optimizer,
            model_state_dict=model_state_dict,
            optim_state_dict=optim_state_dict,
            options=state_dict_options,
        )
        self.lr_scheduler.load_state_dict(extra_state_dict["lr_scheduler"])

        # recover random state
        if "rng" in extra_state_dict:
            self.load_rng_state(extra_state_dict["rng"])

    def save_checkpoint(self, path: str, save_model_only: bool = False, diffusion: bool = False):
        path = self.local_mkdir(path)
        dist.barrier()

        local_path = path
        
        if self.rank == 0:
            # Save HF tokenizer/processor and model config on rank 0 to huggingface/ directory, no matter whether
            # huggingface model is requested to be saved or not.

            unwrap_model = self.model._fsdp_wrapped_module
            hf_config_tokenizer_path = os.path.join(local_path, "huggingface")
            os.makedirs(hf_config_tokenizer_path, exist_ok=True)
            model_config = unwrap_model.config
            generation_config = None
            if unwrap_model.can_generate() and hasattr(model_config, "name_or_path") and model_config.name_or_path:
                try:
                    # Some model's name_or_path is empty if not initialized from pretrained,
                    # in this cases, we don't save generation config.
                    generation_config = GenerationConfig.from_pretrained(model_config.name_or_path)
                    generation_config.save_pretrained(hf_config_tokenizer_path)
                except Exception:
                    # if the generation config isn't available, we don't save it
                    pass

            model_config.save_pretrained(hf_config_tokenizer_path)
            self.processing_class.save_pretrained(hf_config_tokenizer_path)
            print(f"[rank-{self.rank}]: Saved model config and tokenizer class to {os.path.abspath(hf_config_tokenizer_path)}")

            # Also save runtime FSDP config
            fsdp_config_path = os.path.join(local_path, "fsdp_config.json")
            fsdp_config = {
                "FSDP_version": "1",
                "world_size": self.world_size,
            }
            with open(fsdp_config_path, "w") as f:
                json.dump(fsdp_config, f, indent=4)

        
        # Only rank 0 will save hf model and,
        # offload to cpu to save LLMs which may be too large to fit in one GPU

        print(f"[rank-{self.rank}]: Starting gather model state dict")
        state_dict = get_fsdp_full_state_dict(self.model, offload_to_cpu=True, rank0_only=True)
        print(f"[rank-{self.rank}]: Finished gather model state dict")

        if self.rank == 0:
            print(f"[rank-{self.rank}]: Starting save hf_model")

            hf_local_path = os.path.join(local_path, "huggingface")
            os.makedirs(hf_local_path, exist_ok=True)

            unwrap_model = self.model._fsdp_wrapped_module
            model_config = unwrap_model.config

            if "ForTokenClassification" in model_config.architectures[0]:
                from transformers import AutoModelForTokenClassification

                auto_model_cls = AutoModelForTokenClassification
            elif "ForCausalLM" in model_config.architectures[0]:
                from transformers import AutoModelForCausalLM

                auto_model_cls = AutoModelForCausalLM
            elif "ForConditionalGeneration" in model_config.architectures[0]:
                from transformers import AutoModelForVision2Seq

                auto_model_cls = AutoModelForVision2Seq
            else:
                raise NotImplementedError(f"Unknown architecture {model_config['architectures']}")

            with init_empty_weights():
                save_model = auto_model_cls.from_config(model_config, torch_dtype=torch.bfloat16)
            save_model.to_empty(device="cpu")

            if save_model.can_generate():
                if generation_config is not None:
                    save_model.generation_config = generation_config
                else:
                    print(
                        f"Warning: {self.__class__.__name__}.save_checkpoint: Generation config file not found "
                        f"in, using a generation config created from the model config when saving hf_model."
                    )
            print(f"[rank-{self.rank}]: Starting save hf_model")
            save_model.save_pretrained(hf_local_path, state_dict=state_dict)
            print(f"[rank-{self.rank}]: Saved hf_model to {os.path.abspath(hf_local_path)}")
            del state_dict
            del save_model       

        # wait for rank0 to dump hf_model to local
        torch.distributed.barrier()

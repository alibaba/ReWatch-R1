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
import re
import torch
import ray
import json
import time
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from transformers import PreTrainedTokenizer, AutoTokenizer
from vllm import LLM, SamplingParams

from ...protocol import DataProto
from ...utils.torch_dtypes import PrecisionType
from .config import RewardConfig
from .function import FunctionRewardManager

from .our_format_function import calculate_react_reward


ANSWER_JUDGE_PROMPT = """You are an AI assistant who will help me to judge whether two answers are consistent. 

Input Illustration:
[Standard Answer] is the standard answer to the question 
[Model Answer] is the answer extracted from a model's output to this question. 

Task Illustration:
Determine whether [Standard Answer] and [Model Answer] are consistent.
Consistent Criteria:
If the meaning is expressed in the same way, it is also considered consistent.

Output Format: 
1. If they are consistent, output Yes; if they are different, output No.
2. DIRECTLY output Yes or No without any other content.

Question: {question}
[Model Answer]: {response}
[Standard Answer]: {ground_truth}
"""

VIDEO_CONTENT_REWARD_PROMPT = """You are a video understanding expert. You are given a series of <action></action> and <observation></observation> tag. 
The content in <action> </action> contains the action of observing the relevant video clips required for answering the question.
The content in <observation> </observation> contains the corresponding observed visual details.
You need to answer the question based on the content in <action></action> and <observation></observation>. 

Output Format: 
You will directly answer the question without any other content.

**Action and observation for answering the question:**
**Action and observation**: {observation}
**Question**: {question}
"""

ACTION_CONTENT_REWARD_PROMPT = """You are an AI assistant who will help me to judge whether the observation of video is correct. 

Input Illustration:
[Video Content] is detailed video content including timestamps and visual content descriptions of corresponding segments.
[Action] is the an observation action for retrieving or segmenting an video event.
[Observation] is the video observation content of the corresponding action.

Task Illustration:
Determine whether the [Observation] of the [Action] conforms to the [Video Content].

Consistent Criteria:
If the key content concerned by [Action] in [Observation] conforms to the meaning of the corresponding content in [Video Content], it is also considered consistent.
Due to the limited sampling frame rate when observing the video, the time description in [Action] and [Observation] can be within a reasonable error range.

Output Format: 
1. If the [Observation] of the [Action] conforms to the [Video Content], output Yes; if they are different, output No.
2. DIRECTLY output Yes or No without any other content.

[Video Content]: {caption}
[Action]: {action}
[Observation]: {observation}
"""

import re

def score_llm_response_binary(response: str) -> float:
    """
    根据一系列规则对大模型的回复进行打分。

    打分规则:
    1. 基础分:
       - 如果最终答案被<answer>和</answer>包裹，得0.5分。
       - 如果思考过程中的标签 (<action>, <observation>) 使用正确，得0.5分。
         - "正确"意味着:
           - <action>与</action>, <observation>与</observation>必须成对出现。
           - <action>和<observation>区块必须交错出现。
           - <action>区块必须在<observation>区块之前。
    2. 附加分:
       - 每出现一组有效的<action>...</action>和<observation>...</observation>对，额外得0.1分。

    Args:
        response (str): 大模型的完整回复字符串。

    Returns:
        float: 计算出的总分数。
    """
    
    # 规则1: 检查<answer>标签
    # re.DOTALL 使得'.'可以匹配包括换行符在内的任意字符
    answer_pattern = re.compile(r".*?<answer>.*?</answer>\.?", re.DOTALL)
    if not re.fullmatch(answer_pattern, response):
        return -1
    
    extracted_answer = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    extracted_answer = extracted_answer.group(1).strip() if extracted_answer else response.strip()
    if not extracted_answer:
        return -1

    # 规则2 & 3: 检查action/observation标签的结构和顺序
    # 首先，找到所有相关的标签
    tag_pattern = re.compile(r"<(?:/)?action>|<(?:/)?observation>")
    tags = tag_pattern.findall(response)
    
    if not tags:
        return 0.0
    else:
        # 合法的序列长度必须是4的倍数
        # 因为一个完整的单元是 ['<action>', '</action>', '<observation>', '</observation>']
        if len(tags) % 4 == 0:
            for i in range(0, len(tags), 4):
                chunk = tags[i:i+4]
                expected_chunk = ['<action>', '</action>', '<observation>', '</observation>']
                if chunk != expected_chunk:
                    return 0.0
        else:
            return 0.0
    return 1.0

def score_llm_response_lenient(response: str) -> float:
    answer_pattern = re.compile(r".*?<answer>.*?</answer>\.?", re.DOTALL)
    if not re.fullmatch(answer_pattern, response):
        return -1
    
    extracted_answer = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    extracted_answer = extracted_answer.group(1).strip() if extracted_answer else response.strip()
    if not extracted_answer:
        return -1

    # 规则2 & 3: 检查action/observation标签的结构和顺序
    # 首先，找到所有相关的标签
    if not ("<action>" in response and "<observation>" in response and "</action>" in response and "</observation>" in response):
        return 0.0
    return 1.0

def count_action_observation_pairs(response: str) -> int:
    tag_pattern = re.compile(r"<(?:/)?action>|<(?:/)?observation>")
    tags = tag_pattern.findall(response)
    return len(tags) // 4

def count_action(response):
    tag_pattern = re.compile(r"<action>")
    tags = tag_pattern.findall(response)
    return len(tags)

def count_observation(response):
    tag_pattern = re.compile(r"<observation>")
    tags = tag_pattern.findall(response)
    return len(tags)

def format_reward_video_r1(response):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    match = re.fullmatch(pattern, response, re.DOTALL)
    if not match:
        return 0.0
    extracted_answer = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    extracted_answer = extracted_answer.group(1).strip() if extracted_answer else response.strip()
    if not extracted_answer:
        return 0.0
    return 1.0


@ray.remote
class VLLMJudgeWorker:
    """A Ray remote worker that uses vLLM for high-performance LLM judging"""
    
    def __init__(self, 
                 model_path: str, 
                 judge_gpu_count: int = 1,
                 gpu_memory_utilization: float = 0.8,
                 max_model_len: int = 4096,
                 trust_remote_code: bool = True):
        """
        Initialize vLLM judge worker
        
        Args:
            model_path: Path to the judge model
            judge_gpu_count: Number of GPUs to use for the judge model
            gpu_memory_utilization: GPU memory utilization ratio
            max_model_len: Maximum model length
            trust_remote_code: Whether to trust remote code
        """
        self.model_path = model_path
        self.judge_gpu_count = judge_gpu_count
        
        # Initialize tokenizer first
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=trust_remote_code
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"[DEBUG] VLLMJudgeWorker initialized with {judge_gpu_count} GPUs")
        print(f"[DEBUG] Current GPU: {torch.cuda.current_device()}")
        print(f"[DEBUG] Current physical GPU: {ray.get_gpu_ids()}")
        print(f"[DEBUG] CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'None')}")
        
        # Initialize vLLM engine with tensor parallelism
        self.max_model_len = max_model_len
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=judge_gpu_count,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=trust_remote_code,
            dtype=PrecisionType.to_str(PrecisionType.to_dtype("bf16")),
            enforce_eager=True,  # For better performance with small batches
            # disable_log_stats=True,
        )

        print(f"[DEBUG] vllm engine initialized successfully !!!")
        
        # Sampling parameters optimized for judging
        self.sampling_params = SamplingParams(
            temperature=0.1,  # Low temperature for consistent judgments
            max_tokens=256,   # Enough for judgment responses
            top_p=0.9,
            repetition_penalty=1.1,
        )
        
        print(f"VLLMJudgeWorker initialized with {judge_gpu_count} GPUs")
    
    
    
    def format_reward(self, response: str, use_binary_format_reward: bool = True, use_lenient_format_reward: bool = True) -> float:
        if use_binary_format_reward:
            return score_llm_response_binary(response)
        elif use_lenient_format_reward:
            return score_llm_response_lenient(response)
        else:
            return calculate_react_reward(response)
    
    def judge_responses(self, prompts: List[Dict[str, str]], 
                        format_weight: float = 0.1, 
                        use_binary_format_reward: bool = True,
                        use_lenient_format_reward: bool = True,
                        use_video_r1_format_reward: bool = False) -> List[Dict[str, float]]:
        """Judge a batch of responses using vLLM"""
        if not prompts:
            return []
        
        def extract_tag(text):
            # 将CoT中的action与observation提取出来并拼接，用于验证推理过程的正确性
            import re
            action_pattern = r'<action>.*?</action>'
            observation_pattern = r'<observation>.*?</observation>'
            action_results = re.findall(action_pattern, text, re.DOTALL)
            observation_results = re.findall(observation_pattern, text, re.DOTALL)
            observation = ""
            if len(action_results) > 0 and len(action_results) == len(observation_results):
                for act, obs in zip(action_results, observation_results):
                    observation = observation+act+obs+ "\n"
            return observation
        
        def extract_tag_all(text):
            # 将CoT中的action与observation分别提取出来，用于验证观测过程的正确性
            import re
            action_pattern = r'<action>(.*?)</action>'
            observation_pattern = r'<observation>(.*?)</observation>'
            action_results = re.findall(action_pattern, text, re.DOTALL)
            observation_results = re.findall(observation_pattern, text, re.DOTALL)
            tag = []
            if len(action_results) > 0 and len(action_results) == len(observation_results):
                for act, obs in zip(action_results, observation_results):
                    tag.append({
                        "action": act,
                        "observation": obs,
                    })
            return tag
        
        def split_list_by_sizes(lst, sizes):
            # lst包含了rollout内所有action，sizes用于将lst内容划分到rollout的每个回复上
            result = []
            index = 0
            for size in sizes:
                result.append(lst[index:index + size])
                index += size
            return result
            
        # 提取推理内容并使用判断感知内容的正确性
        action_reward_llm_prompts = []
        action_number = []
        for prompt in prompts:
            tags = extract_tag_all(prompt['response'])
            # 判断回复中存在action，且有对应的caption的标注，且cation长度不超过judge模型的最大长度
            if len(tags) > 0 and len(prompt['caption']) > 0 and len(self.tokenizer(prompt['caption'])['input_ids']) < self.max_model_len-2048-256:
                action_number.append(len(tags))
                for tag in tags:
                    llm_prompt = ACTION_CONTENT_REWARD_PROMPT.format(
                        caption=prompt['caption'],
                        action=tag['action'],
                        observation=tag['observation'],
                    )
                    messages = []
                    messages.append({"role": "user", "content": llm_prompt})
                    input_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    action_reward_llm_prompts.append(input_prompt)
            else:
                action_number.append(0)
        assert len(action_reward_llm_prompts) == sum(action_number)
        # 通过caption判断action与observation的正确性，直接输出yes/no
        action_reward_generations = self.llm.generate(action_reward_llm_prompts, self.sampling_params)
        # 每个CoT可能包含多个action，在这里将输出分配到不同的CoT上
        action_reward_generations = split_list_by_sizes(action_reward_generations, action_number)

        # 提取感知内容并使用感知内容预测答案
        content_reward_llm_prompts = []
        for prompt in prompts:
            observation = extract_tag(prompt['response'])
            llm_prompt = VIDEO_CONTENT_REWARD_PROMPT.format(
                observation=observation,
                question=prompt["question"],
            )
            messages = []
            messages.append({"role": "user", "content": llm_prompt})
            input_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            content_reward_llm_prompts.append(input_prompt)
        # 用action与observation内容回答问题
        content_reward_generations = self.llm.generate(content_reward_llm_prompts, self.sampling_params)

        # 推理奖励与答案奖励：判断模型输出与GT的一致性
        llm_prompts = []
        for prompt, content_reward_generation in zip(prompts, content_reward_generations):
            model_response = prompt["response"]
            extracted_answer = re.search(r"<answer>(.*?)</answer>", model_response, re.DOTALL)
            extracted_answer = extracted_answer.group(1).strip() if extracted_answer else model_response.strip()
            if not extracted_answer:
                extracted_answer = model_response
            llm_prompt = ANSWER_JUDGE_PROMPT.format(
                question=prompt["question"],
                response=extracted_answer,
                ground_truth=prompt["ground_truth"]
            )
            messages = []
            messages.append({"role": "user", "content": llm_prompt})
            input_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            llm_prompts.append(input_prompt)

            extracted_answer = content_reward_generation.outputs[0].text.strip()
            llm_prompt = ANSWER_JUDGE_PROMPT.format(
                question=prompt["question"],
                response=extracted_answer,
                ground_truth=prompt["ground_truth"]
            )
            messages = []
            messages.append({"role": "user", "content": llm_prompt})
            input_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            llm_prompts.append(input_prompt)
        # 判断答案与GT的一致性，输出yes/no
        outputs = self.llm.generate(llm_prompts, self.sampling_params)

        scores = []
        # outputs序号单数是答案奖励，双数是推理奖励
        # action_reward_generations包含了每个CoT所有Action的准确率
        for i, (prompt, output, content_reward_output, action_reward_generation) in enumerate(zip(prompts, outputs[::2], outputs[1::2], action_reward_generations)):
            # 正确性奖励
            generated_text = output.outputs[0].text.strip()
            accuracy_score = self._parse_binary_score(generated_text)

            # 推理奖励
            if len(extract_tag(prompt['response'])) > 0:
                content_reward_generated_text = content_reward_output.outputs[0].text.strip()
                content_reward_accuracy_score = self._parse_binary_score(content_reward_generated_text)
            else:
                content_reward_accuracy_score = 0

            # 观测奖励
            if len(action_reward_generation) > 0 and len(prompt['caption']) > 0:
                action_reward_accuracy_scores = []
                for g in action_reward_generation:
                    action_reward_generated_text = g.outputs[0].text.strip()
                    action_reward_accuracy_scores.append(self._parse_binary_score(action_reward_generated_text))
                action_reward_accuracy_score = np.mean(action_reward_accuracy_scores)
            else:
                action_reward_accuracy_score = 0.0
            
            # 格式奖励
            format_score = self.format_reward(prompt["response"], use_binary_format_reward, use_lenient_format_reward)
            # 如果输出没有明确的答案，准确率奖励置为0
            if format_score == -1:
                accuracy_score == 0

            # 最终奖励
            overall = (1 - format_weight) * accuracy_score + format_weight * format_score + \
                      0.5 * (1 - format_weight) * (content_reward_accuracy_score * accuracy_score) + \
                      0.5 * (1 - format_weight) * (action_reward_accuracy_score  * accuracy_score)

            # log信息
            action_count = count_action(prompt["response"])
            observation_count = count_observation(prompt["response"])
            action_observation_count = count_action_observation_pairs(prompt["response"])

            scores.append({
                "overall": overall,
                "accuracy": accuracy_score,
                "content_reward_accuracy_score": content_reward_accuracy_score,
                "action_reward_accuracy_score": action_reward_accuracy_score,
                "format": format_score,
                "action_count": action_count,
                "observation_count": observation_count,
                "action_observation_count": action_observation_count
            })
        # print(f"[DEBUG] content reward outputs: {[output.outputs[0].text.strip() for output in content_reward_generations]}")
        # print(f"[DEBUG] content reward scores: {[s['content_reward_accuracy_score'] for s in scores]}")
        # print(f"[DEBUG] answer judge llm_prompt: {llm_prompts[0]}")
        # print(f"[DEBUG] reasoning outputs: {prompts[0]['response']}")
        # print(f"[DEBUG] answer judge outputs: {outputs[0].outputs[0].text.strip()}")
        # print(f"[DEBUG] answer judge scores: {scores[0]}")
        return scores
    
    
    def _parse_binary_score(self, response: str) -> Dict[str, float]:
        """Parse the LLM response to extract binary scores (0 or 1 only)"""
        response_lower = response.lower().strip()

        if "yes" in response_lower:
            return 1.0
        
        return 0.0
    
    def get_gpu_count(self) -> int:
        """Return the number of GPUs used by this worker"""
        return self.judge_gpu_count


class VLLMJudgeRewardManager(FunctionRewardManager):
    """Reward manager that uses vLLM for high-performance LLM judging"""
    
    def __init__(self, config: RewardConfig, tokenizer: PreTrainedTokenizer):
        # Don't call super().__init__ since we're not using a function file
        self.config = config
        self.tokenizer = tokenizer
        self.diffusion = config.diffusion
        
        # Extract judge configuration
        judge_model_path = getattr(config, 'judge_model_path', 'Qwen/Qwen2.5-7B-Instruct')
        judge_gpu_count = getattr(config, 'judge_gpu_count', 1)
        judge_gpu_memory_utilization = getattr(config, 'judge_gpu_memory_utilization', 0.8)
        judge_max_model_len = getattr(config, 'judge_max_model_len', 4096)
        
        caption_path = config.caption_data_path
        with open(caption_path, "r") as f:
            caption_data = json.load(f)
        self.caption_data = {item["video_path"]: item for item in caption_data}
        
        # Initialize vLLM judge worker with specified GPU count
        print(f"[DEBUG] Start to initialize VLLMJudgeWorker")
        self.judge_worker = VLLMJudgeWorker.options(
            num_gpus=judge_gpu_count
        ).remote(
            model_path=judge_model_path,
            judge_gpu_count=judge_gpu_count,
            gpu_memory_utilization=judge_gpu_memory_utilization,
            max_model_len=judge_max_model_len,
            trust_remote_code=True
        )
        # print(f"[DEBUG] VLLMJudgeWorker initialized successfully !!!")
        
        # Store GPU count for resource management
        self.judge_gpu_count = judge_gpu_count
        
        print(f"VLLMJudgeRewardManager initialized with {judge_gpu_count} GPUs for judge model")

    
    def compute_reward(self, data: DataProto, format_weight: float = 0.2) -> Tuple[torch.Tensor, Dict[str, List[float]]]:
        """Compute binary reward (0 or 1) using vLLM judge for a batch of data"""
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_metrics = defaultdict(list)
        response_ids = data.batch["responses"]
        response_length = data.batch["response_mask"].sum(dim=-1)
        
        # Prepare prompts for vLLM judge
        judge_prompts = []
        for i in range(len(data)):
            valid_response_ids = response_ids[i][:response_length[i]]
            response_str = self.tokenizer.decode(
                valid_response_ids, skip_special_tokens=self.config.skip_special_tokens
            )
            
            # Extract question from the original prompt
            question_str = data.non_tensor_batch["problem"][i]
            ground_truth = data.non_tensor_batch["ground_truth"][i]
            video_path = data.non_tensor_batch['videos'][i]
            
            # Format the judge prompt
            judge_prompt = {
                "question": question_str,
                "ground_truth": ground_truth,
                "response": response_str,
                "caption": self.caption_data.get(video_path, {}).get("caption", "")
            }
            judge_prompts.append(judge_prompt)
        
        # Get binary judgments from vLLM
        scores = ray.get(self.judge_worker.judge_responses.remote(
            judge_prompts, 
            format_weight=format_weight, 
            use_binary_format_reward=self.config.use_binary_format_reward,
            use_lenient_format_reward=self.config.use_lenient_format_reward,
            use_video_r1_format_reward=self.config.use_video_r1_format_reward
        ))
        
        # Process binary scores (ensure they are 0 or 1)
        for i, score in enumerate(scores):
            # Ensure binary reward
            reward = float(score["overall"])  # Should already be 0 or 1
            # assert binary_reward in [0.0, 1.0], f"Reward must be binary, got {binary_reward}"
            
            reward_tensor[i, response_length[i] - 1] = reward
            for key, value in score.items():
                reward_metrics[key].append(value)
        
        return reward_tensor, reward_metrics
    
    def get_judge_gpu_count(self) -> int:
        """Return the number of GPUs used by the judge model"""
        return self.judge_gpu_count


def calculate_available_gpus_for_rl(total_gpus: int, judge_gpu_count: int) -> int:
    """Calculate available GPUs for RL training after allocating GPUs for judge"""
    available_gpus = total_gpus - judge_gpu_count
    if available_gpus <= 0:
        raise ValueError(f"Not enough GPUs. Total: {total_gpus}, Judge needs: {judge_gpu_count}")
    
    print(f"GPU allocation - Total: {total_gpus}, Judge: {judge_gpu_count}, RL: {available_gpus}")
    return available_gpus
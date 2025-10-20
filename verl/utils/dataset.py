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

import math
import os
from collections import defaultdict
from io import BytesIO
from typing import Any, Dict, List, Optional, Union
import json
import time
import tempfile
import errno

import numpy as np
import torch
from datasets import load_dataset
from jinja2 import Template
from PIL import Image
from PIL.Image import Image as ImageObject
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from .flops_counter import VALID_MODLE_TYPE
from ..models.transformers.qwen2_vl import get_rope_index
from ..models.transformers.qwen2_5_omni import get_rope_index_omni
from . import torch_functional as VF
import re
from functools import partial
from verl.utils.vila_remote_code.tokenizer_utils import tokenize_conversation
from verl.utils.vila_remote_code.auto_processor import extract_value_from_conv
from verl.utils.qwen_vl_utils import process_vision_info
from verl.utils.qwen_omni_utils import process_mm_info
import torchvision.transforms.functional as TF
from verl.utils.diffusion_processor import StableDiffusionProcessor
from verl.utils.wan_processor import WanProcessor

def collate_fn(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)
    for feature in features:
        for key, value in feature.items():
            if isinstance(value, torch.Tensor):
                tensors[key].append(value)
            else:
                non_tensors[key].append(value)

    for key, value in tensors.items():
        tensors[key] = torch.stack(value, dim=0)

    for key, value in non_tensors.items():
        non_tensors[key] = np.array(value, dtype=object)

    return {**tensors, **non_tensors}


def process_image(
    image: Union[Dict[str, Any], ImageObject, str], min_pixels: Optional[int], max_pixels: Optional[int]
) -> ImageObject:
    if isinstance(image, str):
        image = Image.open(image)
    elif isinstance(image, dict):
        image = Image.open(BytesIO(image["bytes"]))
    elif isinstance(image, bytes):
        image = Image.open(BytesIO(image))

    image.load()  # avoid "Too many open files" errors
    if max_pixels is not None and (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if min_pixels is not None and (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != "RGB":
        image = image.convert("RGB")

    return image

QUESTION_TEMPLATE_IMAGE = "You are a helpful assistant. The user asks a question, and then you solves it.\n\nPlease first think deeply about the question based on the given image, and then provide the final number. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n\n Question: {question}"
# QUESTION_TEMPLATE_VIDEO = "You are a helpful assistant. The user asks a question, and then you solves it.\n\nPlease first think deeply about the question based on the given video, and then provide the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> the letter of your choice (A, B, C, or D) </answer>.\n\n Question: {question}"
QUESTION_TEMPLATE_OMNI = "Please first think deeply about the question based on the given video and audio, and then provide the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> the letter of your choice (A, B, C, or D) </answer>.\n\n Question: {question}"
QUESTION_TEMPLATE_VIDEO = """You are a video understanding expert. You are given a video and a question. You need to answer the question based on the video content. Please answer the question step by step. When you need more video details, you will re-watch the relevant clips and use <action> and </action> to mark the actions, and use <observation> and </observation> to mark the visual details you observe. When you have enough information to determine the final answer, you will wrap the final answer in <answer> and </answer>.

**Video Information and Question:**
- **Video Duration**: {video_duration}
- **Question**: {question}"""

QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags."
)

TYPE_TEMPLATE = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags."
}

LongVideoReason_instruction_template = "You are a helpful assistant. The user asks a question, and then you solves it.\n\nPlease first think deeply about the question based on the given video, and then provide the final answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.\n\n Question: {question}"

def _get_messages_vila(example: Dict[str, Any],
                       prompt_key: str = "prompt",
                       image_key: str = "images",
                       image_dir: Optional[str] = None,
                       video_key: str = "videos",
                       video_dir: str = None,) -> Dict[str, Any]:
    if video_key in example:
        vision_key = "video"
        vision_value = example[video_key]
        if video_dir is not None and isinstance(vision_value, str):  # image paths
            vision_value = os.path.join(video_dir, vision_value)
        message_key = "video"
        question_template = QUESTION_TEMPLATE_VIDEO
    elif image_key in example:
        vision_key = "image"
        vision_value = example[image_key][0]
        if isinstance(vision_value, ImageObject):
            message_key = "image_pil"
        elif isinstance(vision_value, str):
            vision_key = "image"
        else:
            raise ValueError("Unknown image type", vision_value)
        question_template = QUESTION_TEMPLATE_IMAGE
    else:
        raise ValueError("Unsupported VILA for text only.")

    messages = [{"role": "user", "content": "<%s>" % vision_key + example[prompt_key]}]
    prompt = question_template.format(question=messages[-1]['content'].replace("<%s>" % vision_key, ""))
    messages[-1]['content'] = [
        {"type": vision_key, message_key: vision_value},
        {"type": "text", "text": prompt},
    ]
    return messages, prompt

def _filter_overlong_prompts_vila(example: Dict[str, Any],
                                  tokenizer=None,
                                  max_prompt_length: int = 2048,
                                  prompt_key: str = "prompt",
                                  image_key: str = "images",
                                  image_dir: Optional[str] = None,
                                  video_key: str = "videos",
                                  video_dir: str = None,) -> bool:
    def apply_chat_template_vila(conversation):
        vila_conv = []
        for chat in conversation:
            vila_chat = {"from": "", "value": []}
            if chat["role"] in ("user", "system"):
                # user allows to input image and text
                vila_chat["from"] = "human" if chat["role"] == "user" else "system"
                vila_chat["value"] = extract_value_from_conv(chat)
            elif chat["role"] == "assistant":
                vila_chat["from"] = "gpt"
                vila_chat["value"] = extract_value_from_conv(chat)
            else:
                raise ValueError(f"Unsupported role: {chat['role']} in chat {chat}")
            vila_conv.append(vila_chat)
        return vila_conv

    messages, _ = _get_messages_vila(example, prompt_key, image_key, image_dir, video_key, video_dir)
    messages = apply_chat_template_vila(messages)
    messages[-1]['value'] = messages[-1]['value'][-1]
    inputs = tokenize_conversation(messages, tokenizer, add_generation_prompt=True,
                                   return_ids_only=False)
    return inputs.input_ids[0].size(-1) <= max_prompt_length

def save_tensor_safely(tensor: torch.Tensor, final_path: str):
    """
    Safely saves a tensor to a final path, handling multi-process race conditions.
    Uses the atomic "write to temp file and rename" pattern.

    Args:
        tensor: The PyTorch tensor to save.
        final_path: The desired final path for the cached tensor.
    """
    # Ensure the directory for the cache exists.
    # `exist_ok=True` prevents errors if another process created it first.
    cache_dir = os.path.dirname(final_path)
    os.makedirs(cache_dir, exist_ok=True)

    # Use tempfile to create a unique temporary file in the same directory
    # This ensures the rename operation is on the same filesystem, which is required for atomicity.
    # `delete=False` is crucial because we manage the file's lifecycle ourselves.
    fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix=os.path.basename(final_path) + '.tmp.')
    
    try:
        # Close the file descriptor and write the tensor using torch.save
        os.close(fd)
        torch.save(tensor, tmp_path)
        
        # The atomic operation: rename the temporary file to the final path
        os.rename(tmp_path, final_path)
        # print(f"Process {os.getpid()}: Successfully saved cache to {final_path}")

    except OSError as e:
        # This can happen if another process "won the race" and renamed its file first.
        # We check if the error is because the destination file already exists.
        if e.errno == errno.EEXIST or os.path.exists(final_path):
            # Another process successfully created the file. Our work was redundant.
            # This is not an error, it's an expected outcome of the race.
            # print(f"Process {os.getpid()}: Race lost. Another process saved {final_path} first.")
            pass
        else:
            # A different, unexpected OS error occurred.
            raise
    finally:
        # Crucially, always clean up the temporary file if it still exists.
        # This handles cases where our process wins the race, or if an error occurred
        # before the rename. If we won the race, tmp_path no longer exists.
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def save_json_safely(data: Dict[str, Any], final_path: str):
    """
    Safely saves a dictionary to a final path, handling multi-process race conditions.
    Uses the atomic "write to temp file and rename" pattern.
    """
    cache_dir = os.path.dirname(final_path)
    os.makedirs(cache_dir, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix=os.path.basename(final_path) + '.tmp.')
    try:
        with open(tmp_path, "w") as f:
            json.dump(data, f)
        os.rename(tmp_path, final_path)
    except OSError as e:
        if e.errno == errno.EEXIST or os.path.exists(final_path):
            pass
        else:
            raise
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        config,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        prompt_key: str = "prompt",
        answer_key: str = "answer",
        image_key: str = "images",
        image_dir: Optional[str] = None,
        video_key: str = "videos",
        video_dir: str = None,
        cache_dir: str = None,
        max_prompt_length: int = 1024,
        truncation: str = "error",
        format_prompt: Optional[str] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        filter_overlong_prompts: bool = True,
        vila_model: bool = False,
        diffusion: bool = False,
        is_omni: bool = False,
        audio_max_length: int = 10000,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.prompt_key = prompt_key
        self.answer_key = answer_key
        self.image_key = image_key
        self.image_dir = image_dir
        self.video_key = video_key
        self.video_dir = video_dir
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.filter_overlong_prompts = filter_overlong_prompts
        self.vila_model = vila_model
        self.cache_dir = cache_dir
        self.is_omni = is_omni
        self.audio_max_length = audio_max_length

        self.video_hw = {}
        self.num_tokens_per_frame = -1
        self.video_backup = None
        self.diffusion = diffusion

        self.bucket = None

        self.safe_index = 0

        if "@" in data_path:
            data_path, data_split = data_path.split("@")
        else:
            data_split = "train"

        print(f"[DEBUG] Loading dataset from {data_path} with split {data_split}")

        if os.path.isdir(data_path):
            # when we use dataset builder, we should always refer to the train split
            file_type = os.path.splitext(os.listdir(data_path)[0])[-1][1:].replace("jsonl", "json")
            self.dataset = load_dataset(file_type, data_dir=data_path, split=data_split)
        elif os.path.isfile(data_path):
            file_type = os.path.splitext(data_path)[-1][1:].replace("jsonl", "json")
            self.dataset = load_dataset(file_type, data_files=data_path, split=data_split)
        else:
            # load remote dataset from huggingface hub
            self.dataset = load_dataset(data_path, split=data_split)

        self.format_prompt = None
        if format_prompt:
            with open(format_prompt, encoding="utf-8") as f:
                self.format_prompt = f.read()

        if self.filter_overlong_prompts:
            if self.vila_model:
                _filter_overlong_prompts = partial(_filter_overlong_prompts_vila, tokenizer=self.tokenizer,
                                                   max_prompt_length=max_prompt_length, prompt_key=prompt_key,
                                                   image_key=image_key, image_dir=image_dir, video_key=video_key,
                                                   video_dir=video_dir)
            else:
                _filter_overlong_prompts = self._filter_overlong_prompts
            self.dataset = self.dataset.filter(
                _filter_overlong_prompts, desc="Filtering overlong prompts", num_proc=16,
            )
    
    def _apply_prompt_template(self, example: Dict[str, Any]) -> str:
        if self.config.prompt_name == "video_r1_original":
            if example["question_type"] == 'multiple choice':
                question = example['problem_without_options'] + "Options:\n"
                for op in example["options"]:
                    question += op + "\n"
            else:
                question = example['problem_without_options']
            prompt_str = QUESTION_TEMPLATE.format(Question=question) + TYPE_TEMPLATE[example['question_type']]
            return prompt_str
        elif self.config.prompt_name == "video_r1":
            question = example[self.prompt_key]
            question_type = example["question_type"] if "question_type" in example else ""
            if "multiple_choice" in example and example["multiple_choice"]:
                question_type = "multiple choice"
            prompt_str = QUESTION_TEMPLATE.format(Question=question)
            if question_type in TYPE_TEMPLATE:
                prompt_str = prompt_str + TYPE_TEMPLATE[question_type]
            else:
                prompt_str = prompt_str + TYPE_TEMPLATE["free-form"]
            return prompt_str
        elif self.config.prompt_name == "long_video_reason":
            return LongVideoReason_instruction_template.format(question=example[self.prompt_key])
        else:
            return QUESTION_TEMPLATE_VIDEO.format(question=example[self.prompt_key], video_duration=example["duration_str"])
    
    def _my_build_messages(self, example: Dict[str, Any], load_video: bool = True) -> List[Dict[str, Any]]:
        prompt_str = self._apply_prompt_template(example)

        video = example[self.video_key]
        if self.video_dir is not None:  # video paths
            video = os.path.join(self.video_dir, video)
        
        if not os.path.exists(video) and load_video:
            print(f"视频文件不存在: {video}")
            raise FileNotFoundError(f"视频文件不存在: {video}")
        
        video_config = {
            "type": "video",
            "video": video,
            "total_pixels": self.config.video_total_pixels,
            "min_pixels": self.config.video_min_frame_pixels,
            "max_pixels": self.config.video_max_frame_pixels,
            "fps": self.config.fps,
            "max_frames": self.config.video_max_frames,
        }

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [
                video_config,
                {"type": "text", "text": prompt_str},
            ]},
        ]
        return messages, video

    def _filter_overlong_prompts(self, example: Dict[str, Any]) -> bool:
        messages, video = self._my_build_messages(example, load_video=False)
        if self.image_key in example:
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            images = example[self.image_key] or []
            if self.image_dir is not None and len(images) != 0 and isinstance(images[0], str):  # image paths
                images = [os.path.join(self.image_dir, image) for image in images]

            resized_images = [
                process_image(image, min_pixels=self.min_pixels, max_pixels=self.max_pixels) for image in images
            ] or None
            model_inputs = self.processor(resized_images, [prompt], add_special_tokens=False, return_tensors="pt")
            return model_inputs["input_ids"].size(-1) <= self.max_prompt_length
        else:
            try:
                input_ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
            except Exception as e:
                print(f"[DEBUG] Error applying chat template: {e}")
                print(f"[DEBUG] messages: {messages}")
                print(f"[DEBUG] example: {example}")
                raise e
            return len(input_ids) <= self.max_prompt_length

    def __len__(self):
        return len(self.dataset)
    
    def _my_get_item(self, index):
        example: dict = self.dataset[index]
        messages, video = self._my_build_messages(example)
        max_prompt_length = self.max_prompt_length + self.config.video_max_tokens
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        videos = None
        video_kwargs = None

        if self.cache_dir is not None:
            video_file_name = os.path.basename(video)
            file_name, ext = os.path.splitext(video_file_name)
            video_file_dir = os.path.dirname(video)
            cache_path = os.path.join(video_file_dir, file_name+".pt")
            video_kwargs_cache_path = os.path.join(video_file_dir, file_name+"_kwargs.json")
            if os.path.exists(cache_path):
                try:
                    video_cache = torch.load(cache_path).float()
                    videos = [video_cache]
                    print(f"load video cache from {cache_path}")
                except Exception as e:
                    print(f"Error loading video cache: {e}")
                    videos = None

            if os.path.exists(video_kwargs_cache_path):
                try:
                    with open(video_kwargs_cache_path, "r") as f:
                        video_kwargs_cache = json.load(f)
                    video_kwargs = video_kwargs_cache
                    print(f"load video kwargs cache from {video_kwargs_cache_path}")
                except Exception as e:
                    print(f"Error loading video kwargs cache: {e}")
                    video_kwargs = None

        if videos is None or video_kwargs is None:
            images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True)

            if self.cache_dir is not None:
                save_tensor_safely(videos[0], cache_path)
                save_json_safely(video_kwargs, video_kwargs_cache_path)

        model_inputs = self.processor(text=prompt, images=None, videos=videos, padding=True, return_tensors="pt", **video_kwargs)
        input_ids = model_inputs.pop("input_ids")[0]
        attention_mask = model_inputs.pop("attention_mask")[0]
        example["multi_modal_data"] = {"video": videos}
        example['mm_processor_kwargs'] = video_kwargs

        raw_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")
        example["raw_prompt_ids"] = raw_prompt_ids

        position_ids = get_rope_index(
            self.processor,
            input_ids=input_ids,
            image_grid_thw=model_inputs.get("image_grid_thw"),
            video_grid_thw=model_inputs.get("video_grid_thw"),
            second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
            attention_mask=attention_mask,
        )
        
        video_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
        video_tokens_num = (input_ids==video_token_id).sum()

        input_ids, attention_mask, position_ids = VF.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_length=max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            # left_pad=self.vila_model or self.diffusion, #True,
            left_pad=True,
            truncation=self.truncation,
        )

        video_tokens_num_new = (input_ids==video_token_id).sum()

        video_grid_thw = model_inputs.get("video_grid_thw")[0]
        video_tokens_num_new2 = video_grid_thw[0] * video_grid_thw[1] * video_grid_thw[2] // 4

        assert video_tokens_num == video_tokens_num_new == video_tokens_num_new2, "video tokens num mismatch"

        example["input_ids"] = input_ids
        example["attention_mask"] = attention_mask
        example["position_ids"] = position_ids
        answer = example.pop(self.answer_key)
        if "<answer>" in answer:
            match = re.search(r"<answer>(.*?)</answer>", answer, re.DOTALL)
            example["ground_truth"] = match.group(1)
        else:
            example["ground_truth"] = answer
        example["ground_truth_str"] = example["answer_str"] if "answer_str" in example else ""
        example["question_type"] = example["question_type"] if "question_type" in example else ""
        example["multiple_choice"] = example["multiple_choice"] if "multiple_choice" in example else False
        return example
    

    def _safe_get_item(self, index):
        try:
            example = self._my_get_item(index)
            self.safe_index = index
            return example
        except Exception as e:
            print(f"Error processing example: {e}, use safe get item")
        
        next_index = self.safe_index

        for attempt in range(5):
            try:
                example = self._my_get_item(next_index)
                return example
            except Exception as e:
                print(f"Error processing example: {e}, use safe get item, attempt {attempt+1}")
                next_index = (next_index + 1) % len(self.dataset)
        raise RuntimeError("Failed to get item after 5 attempts")
    
    def __getitem__(self, index):
        return self._safe_get_item(index)

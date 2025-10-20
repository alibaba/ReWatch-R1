import re
# --- 奖励/惩罚常量 (可以根据训练效果进行调整) ---

# 每个有效的 <action>-<observation> 对的基础奖励
# 这是奖励函数的核心，直接鼓励模型生成更多步骤
REWARD_PER_VALID_STEP = 2.0

# 成功生成最终 <answer> 标签的奖励
# 鼓励模型完成任务并给出最终答案
FINAL_ANSWER_BONUS = 2.0

# 惩罚项：如果结构严重错误（例如，没有答案，或标签顺序混乱）
# 负奖励可以有力地阻止模型产生无效输出
MALFORMED_STRUCTURE_PENALTY = -100.0

# 惩罚项：如果 <answer> 标签不在文本末尾
# 确保最终答案是整个思考链的结论
ANSWER_NOT_AT_END_PENALTY = -1.0


def calculate_react_reward(generated_text: str) -> float:
    """
    计算给定生成文本的ReAct格式奖励。
    
    奖励机制:
    - 为每个有效的、成对出现的 <action>...<observation> 序列提供正奖励。
    - 为最终出现的 <answer> 标签提供额外奖励。
    - 对格式错误（如标签缺失、顺序错误）进行惩罚。
    
    Args:
        generated_text: 模型生成的完整文本。
        
    Returns:
        一个浮点数，表示该次生成的奖励分数。
    """
    # 初始化总奖励
    total_reward = 0.0
    
    # 1. 检查最基本的要求：是否存在 <answer> 标签
    # 这是任务完成的标志，如果缺失则直接给予重罚
    if not re.search(r"<answer>.*?</answer>", generated_text, re.DOTALL):
        total_reward =  MALFORMED_STRUCTURE_PENALTY

    # 2. 提取所有 action 和 observation 标签，并记录它们的出现位置
    # 使用 finditer 可以同时获取匹配内容和位置，便于后续的顺序检查
    actions = list(re.finditer(r"<action>.*?</action>", generated_text, re.DOTALL))
    observations = list(re.finditer(r"<observation>.*?</observation>", generated_text, re.DOTALL))
    
    # 3. 验证 ReAct 步骤的数量和顺序
    # 核心逻辑：有效的 ReAct 链必须是 action 和 observation 交替出现
    num_steps = 0
    # 只有当 action 和 observation 数量相同时，才可能是完美的交替结构
    if len(actions) == len(observations) and len(actions) > 0:
        is_sequence_valid = True
        for i in range(len(actions)):
            # 检查是否 action[i] 出现在 observation[i] 之前
            # 并且，如果不是第一个循环，还要确保 observation[i-1] 在 action[i] 之前
            action_pos = actions[i].start()
            observation_pos = observations[i].start()
            
            # 基本顺序检查：action 必须在对应的 observation 之前
            if action_pos > observation_pos:
                is_sequence_valid = False
                break
            
            # 链式顺序检查：确保当前 action 在上一个 observation 之后
            if i > 0:
                prev_observation_pos = observations[i-1].start()
                if prev_observation_pos > action_pos:
                    is_sequence_valid = False
                    break
        
        if is_sequence_valid:
            num_steps = len(actions)

    # 根据有效的步骤数计算奖励
    total_reward += num_steps * REWARD_PER_VALID_STEP
    
    # 如果 action 和 observation 数量不匹配，这是一种格式错误
    # 但由于我们已经通过顺序检查进行了更严格的控制，这里可以不额外惩罚
    # 如果 num_steps 为 0，则这部分奖励自然为 0
    
    # 4. 奖励最终答案
    total_reward += FINAL_ANSWER_BONUS
    
    # 5. 检查 <answer> 标签是否在文本的末尾
    # 一个良好结构的思考链应该以答案作为结束
    cleaned_text = generated_text.strip()
    if not cleaned_text.endswith("</answer>") and not cleaned_text.endswith("</answer>."):
        total_reward += ANSWER_NOT_AT_END_PENALTY
    
    total_reward = total_reward / 10

    total_reward = min(1.0, total_reward)

    total_reward = max(0.0, total_reward)
        
    return total_reward
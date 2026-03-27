caption_prompt = """Analyze the provided video (duration: {duration}) and generate a detailed, chronologically ordered set of dense captions. The goal is to create a coherent narrative that explains the video's progression, focusing on entities and their interactions, as well as the causal relationships between events.

For each segment:
1.  Provide a precise start and end timestamp (format: [MM:SS-MM:SS]).
2.  Write a concise but informative description of what is happening in that segment.
3.  **Entity Focus:**
    *   Identify key entities (people, objects, animals, etc.). And describe the characteristics of each entity.
    *   Maintain consistent identification for each entity across different segments. If an entity's appearance changes, explicitly note this relationship.
    *   If multiple entities are present in the same segment, describe their spatial relationships (e.g., "Person A is to the left of Person B", "Object C is on the table") and social or interactional relationships (e.g., "Person A and Person B are partners", "Person C and Person D are in an adversarial relationship", "Person E is talking to Person F", "Child G is playing with Dog H").
4.  **Event and Narrative Cohesion:**
    *   Describe actions, key objects, and interactions.
    *   Explain how the events in the current segment relate to previous segments or might lead to subsequent events. Highlight any causal links (e.g., "Because the character picked up the key in the previous segment, they are now able to open the door", or "The argument in this segment leads to them leaving in the next").
    *   Strive to build a continuous and logical narrative flow throughout the video description, rather than a series of disconnected observations.
5.  **Full Coverage**: **Importantly**, ensure that the timestamps for all segments are continuous and cover the entire duration ({duration}) of the video, from beginning to end.

Please format the output as:
[MM:SS-MM:SS] Description of the segment, including entity details, relationships, and causal links to other events.
[MM:SS-MM:SS] Description of the next segment, maintaining entity consistency and narrative flow.
...

Now, please analyze the provided video and generate a detailed caption according to the guidelines above.
"""

caption_high_level_prompt = """Analyze the given video (entire duration: {duration}) and generate a brief video description. You need to:

1.  **Intelligent Segmentation**: Divide the video into {segments_num} meaningful segments based on its storyline. Each segment should be as long as possible and encompass a relatively complete event or core scene. The duration of each segment should be controlled at around {segment_duration} minutes (not strictly mandatory).
2.  **Concise Description**: Write a brief and concise description for each segment. As the video might be long, the descriptions do not need to be highly detailed.
3.  **Full Coverage**: **Importantly**, ensure that the timestamps for all segments are continuous and cover the entire duration ({duration}) of the video, from beginning to end.
4.  **Specific Format**: Strictly adhere to the following output format, with each segment on a new line: 
[MM:SS-MM:SS] Description of the segment.

For example:
[00:00-06:52] Description of the first main event or scene at the beginning of the video.
[06:52-14:15] Description of the subsequent development or turning point.
... (and so on, until the end of the video)

Now, please analyze the provided video and generate a brief description according to the guidelines above. Remember you must divide the video into {segments_num} segments.
"""


video_caption_summary_prompt = """I will input a detailed video description with timestamps. Please condense the description of the provided video into very short sentences, describing each segment in a concise manner. Make sure to be extremely brief. Please combine the descriptions of multiple segments in Video Description, and then summarize the content of these segments in one sentence, thereby reducing the total number of segments. **Importantly**, ensure that the timestamps for all segments are continuous and cover the entire duration ({duration}) of the video, from beginning to end.

Please format the output as:
[MM:SS-MM:SS] Description of the segment in one short sentence.
[MM:SS-MM:SS] Description of the next segment in one short sentence.

Video Description:
{video_description}
"""


complex_qa_gen_prompt = """You are an expert AI assistant specializing in complex video analysis and the generation of challenging Question-Answer pairs. I will provide you with a detailed video description, a brief summary and a question type. Your task is to generate a complex, multi-step reasoning question-answer pair that requires information from multiple time segments in the video. You should follow the question type and guidelines for complex question-answer pairs generation to generate the question-answer pair.

# Detailed Video Description
{video_caption}

# Brief Video Summary  
{video_summary}

# Question Type
{question_type}

# Guidelines For Complex Question-Answer Pairs Generation

**Core Requirements:**
1. **Multi-Temporal Complexity**: The question MUST require information from at least 2-3 different time segments of the video to answer correctly. Single-moment questions are not acceptable.
2. **Summary Independence**: The question CANNOT be answered correctly using only the brief video summary. The answer must depend on specific details, sequences, or relationships that are only present in the detailed video description.
3. **Reasoning Depth**: The question should require cross-temporal reasoning, causal relationship analysis, or comparative analysis spanning the video.


**Answer Requirements: Concise, Objective, Verifiable:**

**This is the most important instruction. The goal is a complex question with a simple, factual answer.**

1. **Answer Type**: The answer MUST be a short, factual entity. It should be one of the following:
   - A specific name (e.g., "the red car", "Dr. Smith", "Building A").
   - A number or count (e.g., "3", "five times").
   - A specific, single descriptive word (e.g., "blue", "empty", "broken").
   - A specific location (e.g., "the kitchen", "on the table").

2. **Objectivity and Uniqueness**: The answer must be objective and verifiable directly from the video description. There should only be one single correct answer.

3. **Forbidden Answer Types**: The answer MUST NOT be:
   - A long explanation or summary.
   - A sentence describing a process or reasoning.
   - A subjective or speculative statement (e.g., "he was probably angry").

4. **Length Constraint**: The answer MUST be **under 10 words**.

**The core idea is: the reasoning process to find the answer should be complex, but the final answer itself must be a simple, objective fact extracted through that reasoning.**

**Question Complexity Patterns Requirements (to elicit short, factual answers)**

`Instead of asking open-ended "How" or "Why" questions, reframe them to target a specific piece of information.`

* **INSTEAD OF:** "How does the object evolve from [early timestamp] to [late timestamp]?"
* **ASK:** "After the object is modified at [timestamp1] and moved at [timestamp2], what is its final color at [timestamp3]?" (Answer: "Blue")

* **INSTEAD OF:** "What happens between event X and event Y, and how does this lead to Z?"
* **ASK:** "Considering the tool the person picked up at [timestamp_X] and the material they acquired at [timestamp_Y], what is the specific object they ultimately craft at [timestamp_Z]?" (Answer: "a wooden key")

* **INSTEAD OF:** "How does the person's strategy change throughout the video?"
* **ASK:** "The person first attempts to open the door using a card at [timestamp1], then uses a crowbar at [timestamp2]. What is the final item they use that successfully opens it at [timestamp3]?" (Answer: "the wooden key")

**Specific Guidelines:**
- Use specific timestamp references in your question when helpful for clarity.
- Ensure the question tests understanding of video narrative flow, not just isolated facts.
- The answer should be derived by integrating information from multiple video segments.
- Avoid questions that can be answered by simple scene description or object counting *within a single segment*.

**Quality Checks:**
- Can this question be answered using only the summary? → If YES, reject.
- Does this question require information from multiple time segments? → If NO, reject.  
- `Does the question lead to a short, objective, factual answer (like a name, number, or specific word)? → If NO, rephrase the question.`

**Suitability of Type:**
- If the question type cannot be addressed using any information from the video description, directly output "None".

# Output Format
The output must be in JSON format, structured as follows:

```json
{{
    "question": "(string) The complex, multi-temporal question designed to elicit a short, factual answer.",
    "answer": "(string) The short, objective answer to the question (under 5 words).",
    "relevant_clip_timestamps": "(string) The timestamps sequence of the relevant video segments, in MM:SS-MM:SS format. e.g. 00:00-00:10, 00:10-00:20, 00:20-00:30",
    "reasoning_steps": "(string) Brief explanation of how to use multi-temporal reasoning process to find the final answer."
}}
```

Now, please analyze the video description and generate a complex question-answer pair that meets all the above requirements in the specified JSON format.
"""

event_localization_prompt = """Please design a question that asks for the time duration of a **specific event or action in the video that has clear start and end points**. The question should clearly identify the target event and expect timestamps as the answer. **Do not ask about the content of the event itself; focus only on its timing.

**Focus:** Specific behaviors, actions, state changes, or scene transitions in the video that have clear beginning and end points.

**Question Direction:**
    *   Ask for the time range during which a specific action (e.g., "character starts running," "ball is kicked") occurs.
    *   Ask for the time range when a certain object appears or disappears.
    *   Ask for the time range when a scene transition (e.g., "switching from indoors to outdoors") occurs.
    *   Ask for the precise start and end times or duration of a specific event (e.g., "an explosion," "a fall").
    *   **Keywords/Phrases:** "When does X start/end," "How long does X last," "In what time interval did X happen," "First appearance/last disappearance time."

**Example Question Patterns:**
    *   "In what time range does character A start dancing in the video?"
    *   "From what time point to what time point is the red car visible in the frame?"
    *   "Please find the exact start and end times when the roof is on fire in the video."
"""

temporal_localization_prompt = """Please select a random **timestamp or time interval** from the video and design a question that requires describing **what happened or what was displayed** in the video during that specific time. The question should directly provide the time information and expect a description of the event or scene as the answer. **Do not ask for the time; use the time as a clue for the description.**

*   **Focus:** Visual and auditory content, character actions, object states, scene layouts, etc., within a given specific time point or interval.

*   **Question Direction:**
    *   Given a timestamp, ask "What was happening on screen at that moment?" or "What did you see?"
    *   Given a time interval, ask "What main events occurred during this period?" or "What is the content of the video?"
    *   Require the model to describe the overall situation or specific details at that time point/interval.

*   **Keywords/Phrases:** "At [X:XX]," "From [X:XX] to [Y:YY]," "Describe what happened," "What was seen," "What is there."

*   **Example Question Patterns:**
    *   "What happened in the video at 00:35 seconds?"
    *   "Please describe the main content of the video from 01:10 to 01:25."
    *   "What is character B doing in the video when the time shows 02:03?"
"""

counting_prompt = """Please design a question for the LVLM concerning **countable** objects, people, or repetitive events in the video, asking for their **quantity or frequency of occurrence**. The question should clearly specify the target for counting. **Do not involve other mathematical operations; focus solely on direct counting.**

*   **Focus:** Repeated events, actions, or identifiable identical objects in the video.

*   **Question Direction:**
    *   Ask how many times a specific action (e.g., "jumping," "hitting a ball") occurred in the video.
    *   Ask the number of occurrences of a specific object (e.g., "cars," "people," "balls") at a given moment or throughout the entire video.
    *   Ask how many objects of a certain type there are in total.

*   **Keywords/Phrases:** "How many times," "How many objects," "The number is," "Total number of."

*   **Example Question Patterns:**
    *   "How many times did the cat jump in the video?"
    *   "How many cars appeared in the frame at 00:45 seconds?"
    *   "How many people entered the room throughout the entire video?"
"""

video_plot_analysis_prompt = """Please design a question that requires the LVLM to analyze and explain the video's **narrative logic, character motivations, deeper meanings of events, or the overall theme of the video**. The question should prompt deductive reasoning, not simple factual statements. **Do not ask for the timing of single events or simple counts; focus on higher-level understanding.**

*   **Focus:** The overall storyline, character motivations, deeper meanings of events, narrative structure, themes, character relationships, and underlying messages of the video.

*   **Question Direction:**
    *   Ask the reason for an event or its impact on subsequent plot developments.
    *   Ask for the purpose, intention, or reasons behind a main character's emotional changes.
    *   Summarize the main message, theme, or allegory conveyed by the video.
    *   Analyze the relationships or interactions between characters.
    *   Explain a metaphor or symbolic meaning.

*   **Keywords/Phrases:** "Why," "Reason," "Led to," "Implies what," "Theme is," "Main plot," "Meaning of," "Character relationship."

*   **Example Question Patterns:**
    *   "Why did character A ultimately choose to leave, and what does this imply?"
    *   "What is the core theme this video attempts to convey?"
    *   "How did the occurrence of event B impact the main character's psychological state?"
"""

situational_awareness_prompt =  """Please design a question that requires the LVLM to describe the **overall situation, environmental characteristics, or the immediate state of people/objects** at a specific time point or interval in the video. The question should focus on understanding the 'current scene.' **This differs from plot analysis; it does not focus on cause-and-effect or narrative logic, but rather on the 'here and now' context and states.**

*   **Focus:** Location, time of day (day/night), weather, character's emotional state, object's current condition, and the overall atmosphere of the environment.

*   **Question Direction:**
    *   Ask about the location and environmental characteristics of the current scene.
    *   Ask about a character's feelings or psychological state at a specific moment.
    *   Ask about an object's current condition (e.g., "Is the car door open or closed?").
    *   Describe the overall atmosphere or situation created by the video during a certain time interval.

*   **Keywords/Phrases:** "Current situation is," "Environment is like," "Atmosphere is," "What state is X in," "Background is."

*   **Example Question Patterns:**
    *   "At 00:15 seconds, what are the weather and environment like in the frame?"
    *   "Based on this video segment, how would you describe character C's emotional state?"
    *   "Please describe the overall situation inside the house after the scene switched to indoors."
"""

cause_and_effect_prompt = """Please design a question that requires the LVLM to identify **clear, observable cause-and-effect relationships between two or more events** in the video. The question should focus on 'if A happened, what would be the consequence for B' or 'B happened because of A.' **This differs from plot analysis; it focuses on specific, localized causal chains rather than macroscopic narrative logic.**

*   **Focus:** Direct, observable logical connections between two or more events in the video.
*   **Question Direction:**
    *   Ask what direct result (Event B) was caused by the occurrence of Event A.
    *   Ask what direct cause (Event A) led to the occurrence of a result event B.
    *   Identify a specific step in a chain reaction.
*   **Keywords/Phrases:** "Led to what," "What was the cause," "Caused," "Result is," "Triggered."
*   **Example Question Patterns:**
    *   "In the video, what was the result of the ball falling?"
    *   "What caused the room to suddenly go dark?"
    *   "What happened immediately after character D fell (as a direct consequence)?"
"""

state_changes_prompt = """Please design a question that requires the LVLM to describe **how a specific attribute (e.g., color, position, emotion, integrity) of a certain object or person changed throughout the video**. The question should focus on the 'before' and 'after' states and the process of transformation. **This differs from cause and effect; it focuses on the evolution of an entity's own attributes.**

*   **Focus:** Changes in an object's or character's physical state (open/closed, intact/broken, color, shape, position), behavioral state (standing/sitting, moving/still), emotional state (happy/sad), etc., throughout the video.
*   **Question Direction:**
    *   Ask what changes occurred to an object from its initial state to its final state.
    *   Ask how a character's emotions transitioned.
    *   Ask if and how a specific attribute (e.g., color, size) changed in the video.
*   **Keywords/Phrases:** "How did X change," "From...to...," "Did the state change," "What was the transformation process."
*   **Example Question Patterns:**
    *   "How did the color of this T-shirt change in the video?"
    *   "What emotional transformations did character E undergo from the beginning to the end of the video?"
    *   "What state changes did the door experience in the video?"
"""

reading_prompt = """Please design a question that requires the LVLM to **identify and report visible text information** within the video frames. The question should clearly specify the source of the text to be identified (e.g., a sign, screen, subtitle). **This task requires the LVLM to have OCR capabilities.**

*   **Focus:** All visible text information within the video frames.
*   **Question Direction:**
    *   Ask for the text content on a specific sign, road marker, or object.
    *   Ask for the content of subtitles in the video.
    *   Ask for information displayed on a screen.
    *   Ask for specific numbers or words displayed within a document.
*   **Keywords/Phrases:** "What does X say," "What is the content," "What is displayed," "What is the text information."
*   **Example Question Patterns:**
    *   "What does the shop sign in the video say?"
    *   "Please identify the text information displayed on the phone screen at 01:05 seconds."
    *   "What is the content of the subtitles at the bottom of the video?"
"""

spatial_perception_prompt = """Please design a question that requires the LVLM to describe the **relative spatial positions, movement paths, or spatial relationships with the environment between objects and people** in the video. The question should focus on understanding 'spatial' information in the video. **This requires the LVLM to process 2D or 3D spatial information within the video.**

*   **Focus:** Relative positions between objects (above, below, next to, in front/behind), movement paths of characters, geometric relationships between objects and the environment, and depth information within the space.
*   **Question Direction:**
    *   Ask for the precise position of one object relative to another.
    *   Ask for the movement trajectory or direction of a person or object in space.
    *   Ask about the relationship between an object and the scene boundaries (e.g., screen edges).
    *   Compare the relative distances between different objects.
*   **Keywords/Phrases:** "Where is," "Direction is," "Distance is," "Relative to," "Next to," "Above/Below," "Movement trajectory."
*   **Example Question Patterns:**
    *   "At 00:20 seconds, where is the red ball relative to the blue box?"
    *   "How did the bird move from the branch to the ground (describe its trajectory)?"
    *   "Is the truck in the frame driving to the left or to the right?"
"""

numerical_reasoning_prompt = """Please design a question that requires the LVLM to perform **mathematical calculations or logical reasoning beyond simple counting**, based on numerical information provided or inferable from the video. The question should involve operations such as comparison, estimation, or calculation. **This differs from simple counting; it requires the LVLM to handle more complex numerical processing.**

*   **Focus:** Numerical information that can be inferred from the video, and the mathematical relationships between these numbers.
*   **Question Direction:**
    *   Compare quantities between different groups or at different time points.
    *   Calculate speed based on information provided in the video (e.g., distance, time).
    *   Estimate the time required for a process to complete.
    *   Calculate a certain proportion or percentage.
    *   Questions requiring addition, subtraction, multiplication, or division to derive the answer.
*   **Keywords/Phrases:** "Speed is," "What is the proportion," "What is the difference," "How much more/less," "How long does it take," "Average speed."
*   **Example Question Patterns:**
    *   "If character F runs at the current speed to the finish line, approximately how much more time will it take?"
    *   "Which of the two teams has more members, and by how many?"
    *   "If the object G in the video moves at 5 meters per second, how far did it travel from the left side to the right side of the screen?"
"""

object_recognition_prompt = """Please design a question that requires the LVLM to **identify and name specific objects, people, or animals appearing in the video**. The question should focus on recognizing concrete entities in the image. **This differs from situational awareness; it focuses solely on the name of the entity, not its context.**

*   **Focus:** All recognizable concrete entities within the video frames.
*   **Question Direction:**
    *   Ask what a specific object in the frame is.
    *   Require listing all instances of a specific type (e.g., "vehicles," "animals") that appear in the frame.
    *   Ask for the identity of a specific character.
*   **Keywords/Phrases:** "Identify," "What object," "What type," "Who is," "What are the."
*   **Example Question Patterns:**
    *   "Please identify the breed of this dog appearing in the video."
    *   "Besides people, what other types of vehicles appeared in the frame?"
    *   "Who is this person?"
"""

counterfactual_reasoning_prompt = """Please design a 'hypothetical' question that requires the LVLM to infer the **likely objective, verifiable outcome** if a **specific event in the video did not occur or occurred differently**. The inference must be based on the physical laws, logic, or clear behavioral patterns demonstrated in the video, **avoiding any subjective feelings or purely unverifiable speculation.**

*   **Focus:** The physical causal chain of events in the video, established patterns, or rules of behavior.
*   **Question Direction:**
    *   Hypothesize that a crucial action did not happen, and ask what objective outcome would then occur.
    *   Hypothesize that an environmental condition changed, and ask about its objective impact on events in the video.
    *   Change the initial state of an object, and ask about the objective development of the event.
*   **Keywords/Phrasess:** "What if... happened," "Assume... the result would be," "If X did not happen, what would be the consequence," "If Y changed, how would Z be affected."
*   **Example Question Patterns:**
    *   "If the ball in the video had not been kicked, what would have happened next?"
    *   "Assuming character H did not brake in time, what objective result would follow?"
    *   "If the cup was already broken at the beginning, how would it differ from the video when it falls?"
"""

question_type_guidelines = {
    "event_localization": event_localization_prompt,
    "temporal_localization": temporal_localization_prompt,
    "counting": counting_prompt,
    # "video_plot_analysis": video_plot_analysis_prompt,
    # "situational_awareness": situational_awareness_prompt,
    "cause_and_effect": cause_and_effect_prompt,
    "state_changes": state_changes_prompt,
    "reading": reading_prompt,
    "spatial_perception": spatial_perception_prompt,
    "numerical_reasoning": numerical_reasoning_prompt,
    "object_recognition": object_recognition_prompt,
    "counterfactual_reasoning": counterfactual_reasoning_prompt,
}

question_type_definitions = {
    "event_localization": "Event Localization: This task requires the LVLM to output the precise start and end times of a specific event in the video, based on a natural language query.",
    "temporal_localization": "Temporal Localization: This task provides a timestamp or time interval from the video and requires the LVLM to describe what happened within that specific time.",
    "counting": "Counting: This task requires the LVLM to calculate the frequency of events or actions and to perceive the number of occurrences of specific objects.",
    # "video_plot_analysis": "Video Plot Analysis: This task requires the LVLM to understand the narrative logic of the video and provide explanations for specific events occurring within the plot, or summarize the video's theme, purpose, and character relationships.",
    # "situational_awareness": "Situational Awareness: This task requires the LVLM to understand the overall environment, background, atmosphere, and immediate state of characters or objects at a specific time point or interval in the video.",
    "cause_and_effect": "Cause and Effect: This task requires the LVLM to identify direct causal relationships between specific events in the video, meaning one event directly led to the occurrence of another.",
    "state_changes": "State Changes: This task requires the LVLM to identify temporal changes in the attributes, position, behavior, or emotions of specific objects or characters in the video.",
    "reading": "Reading (OCR): This task requires the LVLM to identify and understand textual information appearing in the video frame (e.g., signs, subtitles, screen displays, document content).",
    "spatial_perception": "Spatial Perception: This task requires the LVLM to understand the relative spatial positions, distances, and movement trajectories between objects, people, and their environment within the video.",
    "numerical_reasoning": "Numerical Reasoning: This task requires the LVLM to perform all mathematical operations other than simple counting, including but not limited to comparison, calculating speed, estimating time, calculating proportions, etc.",
    "object_recognition": "Object Recognition: This task requires the LVLM to identify and name specific objects, people, or animals appearing in the video.",
    "counterfactual_reasoning": "Counterfactual Reasoning: This task requires the LVLM, given the video context, to hypothesize a scenario where a certain event did not occur or occurred differently, and then infer the likely objective, verifiable consequences. This does not involve subjective feelings or pure speculation but is based on physical laws, logic, or established patterns shown in the video.",
}


simple_react_cot_prompt_v2 = """You are a professional video analysis expert. Your task is to analyze a video and answer questions through systematic reasoning using a Thought-Action approach.

## **Available Actions:**

### Action 1: segment_query(start_time, end_time, focus_aspect)
**Description**: Query specific information about a video segment from start_time to end_time, with special attention to the focus_aspect
**Parameters**:
- start_time: Start time in MM:SS format (e.g., "00:15")
- end_time: End time in MM:SS format (e.g., "00:30") 
- focus_aspect: A word, phrase, or sentence describing what to focus on when analyzing this video segment (e.g., "facial expressions", "object movements", "spatial relationships", "text content")
**Output**:
A detailed description of the video segment from start_time to end_time, with special attention to the focus_aspect.
**Call Example**:
```
segment_query(start_time="00:15", end_time="00:30", focus_aspect="facial expressions")
```

### Action 2: segment_retrieval(focus_event)
**Description**: Retrieve start_time and end_time about a specific event or action from the video
**Parameters**:
- focus_event: A word, phrase, or sentence describing the event or action to retrieve information about. Provide a detailed description of the event or action.
**Output**:
- start_time: Start time in MM:SS format (e.g., "00:15")
- end_time: End time in MM:SS format (e.g., "00:30")
**Call Example**:
```
segment_retrieval(focus_event="the person is walking")
```

## **Video Information and Question:**
- **Video Duration**: {video_duration}
- **Question**: {question}
- **Question Type**: {question_type}

## **Current Chain History:**
{chain_history}

## **Instructions:**
1. Based on the current chain history and the question, generate the NEXT step only
2. If this is the first step, start with Thought 1 and Action 1
3. If you have enough information to answer, generate a final Thought and Answer instead of Action
4. Each Action should query specific visual information with focused attention
5. Use the focus_aspect parameter to specify what information you need most from that video segment
6. Do NOT ask about the entire video at once - break it into focused queries on specific time segments
7. Do NOT repeat previous actions - build upon previous observations
8. When generating an Action, Do NOT ask the same query as the Initial Question
9. Keep the reasoning concise and to the point, with no unnecessary details

## **Output Format:**
Generate ONLY the next step in the following format:

If you need more information:
```
Thought N: [Your reasoning about what information you need next based on previous observations]
Action N: segment_query(start_time, end_time, focus_aspect) or segment_retrieval(focus_event)
```

If you have enough information to answer:
```
Thought N: [Your final reasoning leading to the answer]
Answer: [Your final answer to the original question]
```

## **Important Notes:**
- Generate ONLY ONE step at a time
- Be systematic and logical in your approach
- Build upon previous observations rather than starting over
- If you have sufficient information from previous observations, provide the final answer
- Use specific timestamps and clear focus aspects in your segment_query actions

Now, please generate the next step of your reasoning process."""

segment_query_prompt = """Based on the video content described below, extract concise, relevant information specifically about the focus aspect. Provide a focused summary rather than repeating the video description:

**Video Description:**
{video_description}

**Time Segment:** {start_time} to {end_time}
**Focus Aspect:** {focus_aspect}

**Instructions:**
- Extract ONLY information relevant to the focus aspect: {focus_aspect}
- Focus specifically on the time segment from {start_time} to {end_time}
- Provide a concise summary (2-3 sentences maximum)
- DO NOT repeat or paraphrase the entire video description
- Include only the most relevant details that directly relate to the focus aspect
- Be precise and factual, but keep it brief

**Response:**"""

segment_retrieval_prompt = """Based on the video content described below, extract start_time and end_time about a specific event or action from the video.

**Video Description:**
{video_description}

**Focus Event:** {focus_event}

**Instructions:**
- Extract start_time and end_time about the focus event: {focus_event}
- The start_time and end_time should be the time segment that contains the focus event

**Output Format:**
start_time: Start time in MM:SS format (e.g., 00:15)
end_time: End time in MM:SS format (e.g., 00:30)
"""

react_to_natural_prompt_v2 = """You are an expert at converting structured reasoning into natural, flowing first-person narrative. Your task is to transform a ReAct-style chain of thought into a coherent, natural narrative that reads as if a single expert is thinking through the problem step by step.

**Input - Structured ReAct Chain:**
{react_chain}

**Original Question:**
{question}

**Instructions:**
1. Convert the structured format into flowing, natural first-person Chain of Thought ("I think...", "I need to...", "I observe that...")
2. Preserve all reasoning steps and important information
3. Maintain the logical progression of the reasoning
4. Use these specific tags to mark different types of content:
   - Wrap action content with <action> and </action>
   - Wrap observation content with <observation> and </observation>  
   - Wrap the final answer with <answer> and </answer>
5. The tags should be naturally integrated into the narrative, not as rigid structural elements
6. Make it read like a human expert's natural thought process in first person
7. Ensure the narrative flows smoothly from one step to the next
8. Important: Ensure the Natural Chain of Thought is concise and to the point, with no unnecessary details. Make it as short as possible

**Output:**
Provide a natural, flowing first-person narrative that captures the complete reasoning process while seamlessly integrating the required tags. And make it as short as possible.

**Natural Chain of Thought:**"""

import concurrent.futures
from typing import List

import ray

from marti.prompt_templates import messages
from marti.worlds.workflows.base import MultiAgentWorkflow


# Task-specific instruction templates. The raw problem text is injected via {problem}.
# Kept deliberately minimal — pure CAPO has no inter-agent visibility, just a prompt
# and a response.
_TASK_TEMPLATES = {
    "math": (
        "{problem}\n\n"
        "Please reason step by step, and put your final answer within \\boxed{{}}."
    ),
    "coding": (
        "{problem}\n\n"
        "First analyze the requirements and form a step-by-step plan. "
        "Then provide your Python code to solve the problem. "
        "The code should be enclosed within ```python and ``` tags."
    ),
    "science": (
        "{problem}\n\n"
        "Please reason step by step. "
        "The final answer should be a decimal number enclosed within \\boxed{{}}."
    ),
}
_DEFAULT_TEMPLATE = "{problem}\n\nPlease reason step by step and provide your final answer."


def format_problem(problem, task):
    return _TASK_TEMPLATES[task].format(problem=problem)


class MultiAgentParallel(MultiAgentWorkflow):
    """
    Pure-parallel workflow for CAPO.

    Behavior
    --------
    n agents independently solve the same m problems. Each agent produces exactly
    one response per problem, and agents never see each other's outputs.

    History format
    --------------
    histories[prob_idx][agent_idx] = [
        {"user": <problem>, "assistant": <response>,
         "agent_id": <int>, "turn_id": 0}
    ]

    This matches the shape that `MultiAgentRewardAllocation` and the
    multi-agents-debate sample builder in `multi_agent_world.py` expect, so the
    existing reward allocation and per-agent sample construction code paths can
    be reused without modification.

    Why a single-element list per (prob, agent)?
    The debate workflow uses `histories[prob][agent] = [turn_dict, ...]`, and
    `MultiAgentRewardAllocation.run()` dispatches on
    `isinstance(histories[0][0], list)`. Wrapping in a list lets us reuse both
    the reward allocator and the debate-style sample builder (which iterates
    `for turn in agent`).
    """

    def __init__(
        self,
        agent_list,
        sampling_params,
        template_id=-1,  # unused, kept for base-class signature compat
        *args,
        **kwargs,
    ):
        super().__init__(
            agent_list=agent_list,
            template_id=template_id,
            sampling_params=sampling_params,
        )
        self.histories = []

    # ------------------------------------------------------------------
    # Per-agent generation
    # ------------------------------------------------------------------
    def _generate_for_agent(
        self,
        problems: List[str],
        tasks: List[str],
        agent,
        agent_id: int,
    ) -> list:
        """One agent generates responses for all problems."""
        tokenizer = agent["tokenizer"]
        llms = agent["llms"]
        thinking_mode = agent.get("enable_thinking", False)

        # Format problem with the task-appropriate template.
        formatted = [format_problem(problem, task) for problem, task in zip(problems, tasks)]

        # Apply chat template for the agent's tokenizer.
        chat_prompts = [
            tokenizer.apply_chat_template(
                messages(p, task == "coding"),
                tokenize=False,
                add_generation_prompt=True, enable_thinking=thinking_mode,
            )
            for p, task in zip(formatted, tasks)
        ]

        # Fan out across this agent's vLLM engines.
        all_output_refs = []
        per_engine_batch = (len(chat_prompts) + len(llms) - 1) // len(llms)
        for i, llm in enumerate(llms):
            chunk = chat_prompts[i * per_engine_batch : (i + 1) * per_engine_batch]
            if chunk:
                params = self.sampling_params
                if "rollout_seed" in agent:
                    from copy import deepcopy
                    params = [deepcopy(self.sampling_params) for _ in chunk]
                    for j, request in enumerate(params):
                        request.seed = agent["rollout_seed"] + i*per_engine_batch + j
                all_output_refs.append(
                    llm.generate.remote(chunk, sampling_params=params)
                )

        all_outputs = sum(ray.get(all_output_refs), [])
        if any(len(o.outputs)!=1 or o.outputs[0].finish_reason not in ("stop","length") for o in all_outputs):
            raise RuntimeError("invalid rollout termination")
        return [(o.outputs[0].text, list(o.prompt_token_ids), list(o.outputs[0].token_ids),
                 o.outputs[0].finish_reason == "length")
                for o in all_outputs]

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------
    def run(self, problems: List[str], tasks: List[str], **kwargs):
        """All agents generate independently, fully in parallel."""
        num_problems = len(problems)
        num_agents = len(self.agent_list)

        # histories[prob_idx][agent_idx] = [turn_dict]
        self.histories = [
            [None for _ in range(num_agents)] for _ in range(num_problems)
        ]

        # Each agent gets its own thread; inside the thread the agent fans out
        # across its vLLM engines via Ray. No data is shared between threads,
        # so there is no inter-agent visibility.
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=num_agents
        ) as executor:
            future_to_agent_id = {
                executor.submit(
                    self._generate_for_agent, problems, tasks, agent, agent_id
                ): agent_id
                for agent_id, agent in enumerate(self.agent_list)
            }
            for future in concurrent.futures.as_completed(future_to_agent_id):
                agent_id = future_to_agent_id[future]
                texts = future.result()
                if len(texts) != num_problems:
                    raise RuntimeError("incomplete rollout")

                for prob_idx, (text, prompt_ids, response_ids, truncated) in enumerate(texts):
                    self.histories[prob_idx][agent_id] = [
                        {
                            "user": format_problem(problems[prob_idx], tasks[prob_idx]),
                            "assistant": text,
                            "tokens": (prompt_ids, response_ids),
                            "truncated": truncated,
                            "agent_id": agent_id,
                            "turn_id": 0,
                        }
                    ]

    def get_history(self):
        return self.histories

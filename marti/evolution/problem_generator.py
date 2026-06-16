"""
Self-Evolution Problem Generator.

Each agent (共 n 个) generates 1 problem, resulting in n problems total.
Then each agent solves all n problems, generating k responses per problem
for Level 3 (response-level) advantage calculation.

Workflow:
  1. Each agent generates 1 problem via vLLM
  2. All agents solve all n problems (each generates k responses)
  3. Score problems via RM or LLM-as-judge
  4. Return structured data for REINFORCE* advantage computation
"""
import ray
import torch
from vllm import SamplingParams
from typing import List, Dict, Optional


class ProblemGenerator:
    """
    Self-evolution problem generation.

    When enabled:
    - Each agent generates 1 problem → n problems total
    - Each agent solves all n problems → k responses per problem
    - Used as rollout data for REINFORCE* advantage computation
    """

    def __init__(self, args, tokenizer=None):
        self.args = args
        self.tokenizer = tokenizer
        self.scoring_method = getattr(args, "problem_scoring_method", "llm_judge")
        self.generation_prompt = getattr(
            args, "problem_generation_prompt",
            "请生成一道需要多步推理的数学题，题目应该有明确的、可验证的答案。"
            "请只输出题目本身，不要输出解答。\n\n题目："
        )

    def generate_problems(
        self,
        agent_list: list,
        sampling_params: Optional[SamplingParams] = None,
    ) -> List[dict]:
        """
        Each agent generates 1 problem.

        Args:
            agent_list: list of Agent objects
            sampling_params: vLLM sampling parameters

        Returns:
            List of dicts: [{"problem": str, "agent_id": str}, ...]
        """
        if sampling_params is None:
            sampling_params = SamplingParams(
                temperature=1.0,
                top_p=0.95,
                max_tokens=512,
                min_tokens=16,
            )

        problems = []
        refs = []

        for agent in agent_list:
            if agent.vllm_engines is None or len(agent.vllm_engines) == 0:
                continue

            # Use the first vLLM engine to generate a problem
            llm = agent.vllm_engines[0]
            ref = llm.generate.remote(
                [self.generation_prompt],
                sampling_params=sampling_params,
            )
            refs.append((agent.agent_id, ref))

        for agent_id, ref in refs:
            try:
                results = ray.get(ref)
                if results and len(results) > 0:
                    problem_text = results[0].outputs[0].text.strip()
                    problems.append({
                        "problem": problem_text,
                        "agent_id": agent_id,
                    })
            except Exception as e:
                print(f"[ProblemGenerator] Failed to generate problem for {agent_id}: {e}")

        return problems

    def all_agents_solve_all_problems(
        self,
        agent_list: list,
        problems: List[dict],
        k: int = 1,
        sampling_params: Optional[SamplingParams] = None,
    ) -> Dict[str, Dict[int, List[str]]]:
        """
        Each agent solves all n problems, generating k responses per problem.

        Args:
            agent_list: list of Agent objects
            problems: list of problem dicts from generate_problems()
            k: number of responses per problem per agent
            sampling_params: vLLM sampling parameters

        Returns:
            {agent_id: {problem_idx: [response_1, ..., response_k]}}
        """
        if sampling_params is None:
            sampling_params = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                max_tokens=1024,
                min_tokens=1,
            )

        results = {}
        problem_texts = [p["problem"] for p in problems]

        for agent in agent_list:
            if agent.vllm_engines is None or len(agent.vllm_engines) == 0:
                continue

            agent_id = agent.agent_id
            results[agent_id] = {}

            # Expand problems for k responses
            expanded_prompts = []
            for idx, problem in enumerate(problem_texts):
                for _ in range(k):
                    expanded_prompts.append((idx, problem))

            # Distribute across vLLM engines
            prompt_texts = [p[1] for p in expanded_prompts]
            all_refs = []
            batch_size = max(1, len(prompt_texts) // len(agent.vllm_engines))

            for i, llm in enumerate(agent.vllm_engines):
                batch = prompt_texts[i * batch_size:(i + 1) * batch_size]
                if batch:
                    ref = llm.generate.remote(batch, sampling_params=sampling_params)
                    all_refs.append((i, ref))

            # Collect results
            all_outputs = []
            for engine_idx, ref in all_refs:
                try:
                    outputs = ray.get(ref)
                    all_outputs.extend(outputs)
                except Exception as e:
                    print(f"[ProblemGenerator] Engine {engine_idx} failed: {e}")

            # Organize by problem
            output_idx = 0
            for idx, problem in enumerate(expanded_prompts):
                problem_idx = problem[0]
                if problem_idx not in results[agent_id]:
                    results[agent_id][problem_idx] = []
                if output_idx < len(all_outputs):
                    text = all_outputs[output_idx].outputs[0].text.strip()
                    results[agent_id][problem_idx].append(text)
                    output_idx += 1

        return results

    def score_solutions(
        self,
        problems: List[dict],
        solutions: Dict[str, Dict[int, List[str]]],
    ) -> Dict[str, Dict[int, List[float]]]:
        """
        Score problem-solution pairs.

        Args:
            problems: list of problem dicts
            solutions: from all_agents_solve_all_problems()

        Returns:
            {agent_id: {problem_idx: [score_1, ..., score_k]}}
        """
        if self.scoring_method == "rule":
            return self._rule_based_scoring(problems, solutions)
        elif self.scoring_method == "llm_judge":
            return self._llm_judge_scoring(problems, solutions)
        else:
            return self._rule_based_scoring(problems, solutions)

    def _rule_based_scoring(
        self,
        problems: List[dict],
        solutions: Dict[str, Dict[int, List[str]]],
    ) -> Dict[str, Dict[int, List[float]]]:
        """Simple rule-based scoring."""
        scores = {}
        for agent_id, agent_solutions in solutions.items():
            scores[agent_id] = {}
            for problem_idx, response_list in agent_solutions.items():
                scores[agent_id][problem_idx] = []
                for response in response_list:
                    score = 0.0
                    if len(response) > 50:
                        score += 0.3
                    if "\\boxed" in response:
                        score += 0.3
                    if any(c in response for c in ["=", "+", "-", "*"]):
                        score += 0.2
                    if len(response) < 2000:
                        score += 0.2
                    scores[agent_id][problem_idx].append(score)
        return scores

    def _llm_judge_scoring(
        self,
        problems: List[dict],
        solutions: Dict[str, Dict[int, List[str]]],
    ) -> Dict[str, Dict[int, List[float]]]:
        """LLM-as-judge scoring (placeholder - uses rule-based for now)."""
        # TODO: implement proper LLM-as-judge scoring
        return self._rule_based_scoring(problems, solutions)

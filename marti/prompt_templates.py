SYSTEM = r"You are a helpful assistant. Solve the following problem step by step. Present your final answer inside \boxed{}."
PROGRAM = ("You are a helpful assistant. Write a complete, self-contained Python function that solves "
           "the following problem. Include all necessary imports. The function should pass the provided test cases.")


def messages(query, coding):
    return [{"role":"system","content":PROGRAM if coding else SYSTEM},
            {"role":"user","content":query}]

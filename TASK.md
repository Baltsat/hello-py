# Objective

Your objective is to create an RL task for LLM training. An RL task consists of a prompt, along with some tools and data, and a way to verify whether the task has been completed successfully. The task should teach the model a skill useful in the normal work of an ML engineer or researcher. The task should also satisfy the pass-rate requirements. We’ve provided some example tasks below.

Use Anthropic API key.

For inspiration, you can take a look at SWE_Bench_Pro, which is a collection of realistic software engineering style tasks.

# Requirements

The task should resemble the kinds of things an ML engineer or ML researcher might do

For each task the model must succeed between 10% and 40% of the time. You can measure this by running a task against the model at least 10 times and averaging.
The prompt must precisely encapsulate what’s verified by the grading function.
Every possible correct solution should be allowed by the grader.
For example, avoid checking for exact match against a string of code when other solutions exist.
Every requirement contained in the prompt should be checked.
For example, if the prompt asks for a dataset filtered by a certain criteria, it should be very difficult to guess the correct answer without having correctly performed filtering.
The task should teach the model something interesting and novel, or address a general weakness in the model.
There should be multiple approaches to solving the task, and the model should fail the task for a variety of reasons, and not just one reason.
The model shouldn’t fail for task-unrelated reasons like not being good at using the tools it’s given. You may need to modify the tools so that they’re suitable for the model.
The task should be concise and easy for a person to review. Using AI is totally fine, but please ensure the output is relevant and not overly verbose.
Great submissions can typically be completed in under 300 lines of code (including task instructions, grading, maybe a custom tool, or a script to download a dataset).

# Example Task Ideas

(Your task doesn’t have to be any of these! This is just for illustrative purposes)
Implement a technique from an ML paper
Ask the model to write a CUDA kernel
Ask the model to clean a dataset

# 💡 Pro Tips for Candidates

To help you make the most of this assignment:
Choose an interesting and meaningful domain. Tasks that touch on areas like scientific concepts tend to perform best — they’re engaging and highlight the model’s reasoning ability.
Include tool usage. Most production tasks rely on tools (like code execution or data processing). Try to include at least one relevant tool if it makes sense for your task.
Keep it coherent. The task should be self-contained and clearly measurable. If a small sequence of subtasks (curriculum-style) helps demonstrate one coherent goal, that’s acceptable.
Aim for balance. The task should be challenging enough that the model succeeds about 10–40% of the time — not trivial, not impossible.
Be clear and precise. Make sure the grading function directly reflects what’s asked in the prompt.

## Job Description

RL Environments Engineer (Remote, Contractor)
Tags
RL Environments; Python; MLE; SWE; LLM Tasks; Difficulty Distribution; Remote Contractor; PST Overlap (≥4h); Full time (40h/week); Fast Edits (24h); 1 Task / 3–5h; Targets Specific Model
About the company
Preference Model is building the next generation of training data to power the future of AI. Today's models are powerful but fail to reach their potential across diverse use cases because so many of the tasks that we want to use these models for are outside of their training data distribution. Preference Model creates reinforcement learning environments that encapsulate real-world use cases, enabling AI systems to practice, adapt, and learn from feedback grounded in reality. We seek to bring the real world into distribution for the models.

Our founding team has previous experience on Anthropic’s data team building data infrastructure, tokenizers, and datasets behind the Claude model. We are partnering with leading AI labs to push AI closer to achieving its transformative potential.
Brief Description of the Vacancy
We’re hiring RL Environments Engineers to design and build MLE/SWE environments that deliver high-quality, diverse tasks with minimal supervision. You will target a specific language model, meet a defined difficulty distribution, and deliver about one task every 3–5 hours. This is a remote contractor role with ≥4 hours overlap to PST and advanced English (C1/C2) required.

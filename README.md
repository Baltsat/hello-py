# hello-py

This repository runs an RL-style task against an Anthropic model. The task asks the
model to compute a macro-F1 score over a filtered subset of a local CSV and submit
the result using tools.

Setup instructions:

1. Clone the repository:

    ```
    git clone https://github.com/preferencemodel/hello-py.git
    ```

2. Navigate to the project directory:

    ```
    cd hello-py
    ```

3. Set up `ANTHROPIC_API_KEY` environment variable:

    ```
    export ANTHROPIC_API_KEY=your_api_key_here
    ```

4. Run the agent:
    ```
    uv run main.py
    ```

## Task Description

Dataset: `data/classify_predictions.csv` with columns `id, split, domain, label, pred`.

The model must:

-   Filter rows where `split == 'test'` and `domain ∈ {'news','blogs'}`
-   Exclude rows whose `label == 'neutral'`
-   Compute macro-F1 over remaining classes (0/0 treated as 0), then round to 4 decimals
-   Use only Python standard library within the `python_expression` tool
-   Submit the float via the `submit_answer` tool (do not print the answer)

The grader computes a reference answer programmatically and accepts submissions
within an absolute tolerance of 1e-4 after rounding both to 4 decimals.

## Execution Modes

The test suite supports both concurrent and sequential execution.

To change modes, edit the `concurrent` parameter at the bottom of `main.py`:

```python
asyncio.run(main(concurrent=True))
asyncio.run(main(concurrent=False))
```

When running concurrently, results print as they complete (not in run order) for faster overall execution.

## Architecture

```mermaid
flowchart LR
  U[Prompt] --> A[Agent Loop]
  A -->|tool_use| P[python_expression]
  P -->|stdout JSON| A
  A -->|tool_use| S[submit_answer]
  S -->|answer| G[Grader]
  D[(data/classify_predictions.csv)] --> P
  G --> R[Pass/Fail per run]
  R --> PR[10-run Pass Rate]
```

## Evaluation details and calibration

-   Task implemented: compute macro-F1 on a filtered CSV subset and submit a 4-decimal float via tools.
-   Grading: the harness computes a programmatic reference using the same filtering and metric and accepts if the submitted value matches after rounding (abs diff ≤ 1e-4). Multiple correct implementations are allowed.
-   Diagnostics: when a run fails, the harness prints a likely mistake classification (e.g., accuracy instead of macro-F1, included `neutral`, failed to strip whitespace before filtering, non-numeric submission).
-   Calibration: the dataset includes mild whitespace noise in `domain` values (e.g., `" news"`, `"blogs "`). The prompt intentionally omits an explicit stripping requirement to keep the task challenging. The grader remains strict and always strips for the reference.

### Typical model mistakes (why failures occur)

-   Computes micro-accuracy (or micro-F1) instead of macro-F1 (unweighted mean of per-class F1 over classes with support).
-   Includes `neutral` in the averaging, contrary to the task.
-   Fails to trim whitespace before filtering by `split/domain/label`, producing a mismatched subset.
-   Submits non-numeric output or prints instead of calling the `submit_answer` tool.

### Current calibration

-   On 10 trials, observed pass rate ≈ 30% (within the target 10–40% band).

import asyncio
import json
import csv
from collections.abc import Callable
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, TypedDict

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam

MAX_TOKENS = 2000


class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    """
    try:
        namespace = {}
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, namespace, namespace)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}


def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return numerator/denominator, treating 0/0 as 0.0."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_macro_f1(
    dataset_path: str,
    splits: set[str],
    domains: set[str],
    exclude_labels: set[str],
    *,
    strip_fields: bool = True,
) -> float:
    """
    Compute macro-F1 on filtered subset of a CSV.

    CSV columns: id,split,domain,label,pred
    Filter: keep rows where split in `splits` and domain in `domains`,
            and exclude rows where label in `exclude_labels`.
    Classes included in macro-average are those having at least one
    true instance (support > 0) in the filtered data.
    """
    # Collect per-class TP, FP, FN only over filtered rows
    tp: dict[str, int] = {}
    fp: dict[str, int] = {}
    fn: dict[str, int] = {}
    support: dict[str, int] = {}

    with open(dataset_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_split = row.get("split", "")
            raw_domain = row.get("domain", "")
            raw_label = row.get("label", "")
            raw_pred = row.get("pred", "")

            split = raw_split.strip() if strip_fields else raw_split
            domain = raw_domain.strip() if strip_fields else raw_domain
            label = raw_label.strip() if strip_fields else raw_label
            pred = raw_pred.strip() if strip_fields else raw_pred

            if split not in splits:
                continue
            if domain not in domains:
                continue
            if label in exclude_labels:
                continue

            # Track support for ground-truth class
            support[label] = support.get(label, 0) + 1

            if pred == label:
                tp[label] = tp.get(label, 0) + 1
            else:
                # Predicted a different class: counts as FN for true class
                fn[label] = fn.get(label, 0) + 1
                # and FP for the predicted class (even if that class has zero support)
                fp[pred] = fp.get(pred, 0) + 1

    # Compute macro-F1 over classes with support > 0
    f1_values: list[float] = []
    for cls, sup in support.items():
        if sup <= 0:
            continue
        tp_c = float(tp.get(cls, 0))
        fp_c = float(fp.get(cls, 0))
        fn_c = float(fn.get(cls, 0))
        precision_c = _safe_divide(tp_c, tp_c + fp_c)
        recall_c = _safe_divide(tp_c, tp_c + fn_c)
        f1_c = _safe_divide(2.0 * precision_c * recall_c, precision_c + recall_c)
        f1_values.append(f1_c)

    if not f1_values:
        return 0.0
    return sum(f1_values) / len(f1_values)


def make_grader(
    dataset_path: str,
    splits: set[str],
    domains: set[str],
    exclude_labels: set[str],
    atol: float = 1e-4,
) -> Callable[[Any], bool]:
    """
    Factory returning a grader that computes the reference answer on-demand and
    checks that the submitted value is within absolute tolerance of the
    reference after rounding both to 4 decimals.
    """

    def _parse_float(value: Any) -> float | None:
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except Exception:
                return None
        return None

    def _grade(submitted: Any) -> bool:
        ref = compute_macro_f1(dataset_path, splits, domains, exclude_labels)
        ref_rounded = round(ref, 4)
        sub_val = _parse_float(submitted)
        if sub_val is None:
            return False
        sub_rounded = round(sub_val, 4)
        return abs(sub_rounded - ref_rounded) <= atol

    return _grade


def compute_accuracy(
    dataset_path: str,
    splits: set[str],
    domains: set[str],
    exclude_labels: set[str],
    *,
    strip_fields: bool = True,
) -> float:
    """Compute accuracy on filtered subset (after exclusions)."""
    total = 0
    correct = 0
    with open(dataset_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_split = row.get("split", "")
            raw_domain = row.get("domain", "")
            raw_label = row.get("label", "")
            raw_pred = row.get("pred", "")

            split = raw_split.strip() if strip_fields else raw_split
            domain = raw_domain.strip() if strip_fields else raw_domain
            label = raw_label.strip() if strip_fields else raw_label
            pred = raw_pred.strip() if strip_fields else raw_pred

            if split not in splits:
                continue
            if domain not in domains:
                continue
            if label in exclude_labels:
                continue
            total += 1
            if pred == label:
                correct += 1
    return (correct / total) if total > 0 else 0.0


def diagnose_submission(
    submitted: Any,
    dataset_path: str,
    splits: set[str],
    domains: set[str],
    exclude_labels: set[str],
    *,
    atol: float = 1e-4,
) -> str | None:
    """Attempt to classify common mistake patterns based on the submitted value."""
    try:
        sub_val = float(submitted)
    except Exception:
        return "non-numeric submission"

    sub_val = round(sub_val, 4)

    # 1) Accuracy (micro) instead of macro-F1
    acc = round(
        compute_accuracy(dataset_path, splits, domains, exclude_labels, strip_fields=True),
        4,
    )
    if abs(sub_val - acc) <= atol:
        return "computed accuracy (micro) instead of macro-F1"

    # 2) Included 'neutral' in averaging
    f1_inc_neu = round(
        compute_macro_f1(
            dataset_path, splits, domains, exclude_labels=set(), strip_fields=True
        ),
        4,
    )
    if abs(sub_val - f1_inc_neu) <= atol:
        return "included 'neutral' class in macro-F1"

    # 3) Did not strip whitespace in fields, altering the filtered subset
    f1_no_strip = round(
        compute_macro_f1(
            dataset_path, splits, domains, exclude_labels=exclude_labels, strip_fields=False
        ),
        4,
    )
    if abs(sub_val - f1_no_strip) <= atol:
        return "failed to strip whitespace before filtering (subset mismatch)"

    return None


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = "claude-haiku-4-5",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=MAX_TOKENS, tools=tools, messages=messages
        )

        assert response.stop_reason in ["max_tokens", "tool_use", "end_turn"], (
            f"unsupported stop_reason {response.stop_reason}"
        )
        if response.stop_reason == "max_tokens":
            print(
                f"Model reached max_tokens limit {MAX_TOKENS}. Increase "
                "MAX_TOKENS, simplify your task, or update the code to provide "
                "a message back to the model when it exceeds MAX_TOKENS."
            )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python_expression":
                        expr: str | None = None
                        if isinstance(tool_input, dict):
                            if isinstance(tool_input.get("expression"), str):
                                expr = tool_input["expression"]
                            elif isinstance(tool_input.get("code"), str):
                                expr = tool_input["code"]
                        elif isinstance(tool_input, str):
                            expr = tool_input

                        if expr is None:
                            result = {"result": None, "error": "invalid input for python_expression"}
                        else:
                            if verbose:
                                print("\nInput:")
                                print("```")
                                for line in expr.split("\n"):
                                    print(f"{line}")
                                print("```")
                            result = handler(expr)
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                    elif tool_name == "submit_answer":
                        answer_value: Any
                        if isinstance(tool_input, dict):
                            if "answer" in tool_input:
                                answer_value = tool_input["answer"]
                            elif "value" in tool_input:
                                answer_value = tool_input["value"]
                            else:
                                answer_value = None
                        else:
                            answer_value = tool_input

                        result = handler(answer_value)
                        submitted_answer = result["answer"]
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    expected_answer: Any,
    verbose: bool = False,
    grader: Callable[[Any], bool] | None = None,
) -> tuple[int, bool, Any]:
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=5,
        verbose=verbose,
    )

    if grader is not None:
        success = grader(result)
    else:
        success = result == expected_answer

    if success:
        print(f"✓ Run {run_id}: SUCCESS - Got {result}")
    else:
        print(f"✗ Run {run_id}: FAILURE - Got {result}, expected {expected_answer}")
        # Attempt to classify mistake for diagnostics
        classification = diagnose_submission(
            result,
            dataset_path="data/classify_predictions.csv",
            splits={"test"},
            domains={"news", "blogs"},
            exclude_labels={"neutral"},
        )
        if classification:
            print(f"  ↳ Likely mistake: {classification}")

    return run_id, success, result


async def main(concurrent: bool = True):
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Will be passed to exec(). Use print() to output something. Returns stdout. ",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The final answer to submit"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    # Run the test 10 times and track success rate
    num_runs = 10

    # Task configuration for macro-F1
    dataset_path = "data/classify_predictions.csv"
    splits = {"test"}
    domains = {"news", "blogs"}
    exclude_labels = {"neutral"}

    # Compute reference value programmatically and build a tolerant grader
    reference_value = compute_macro_f1(dataset_path, splits, domains, exclude_labels)
    expected_answer = round(reference_value, 4)
    grader = make_grader(dataset_path, splits, domains, exclude_labels)

    # Exact prompt for the RL task
    prompt = (
        "You are given a local CSV at data/classify_predictions.csv with columns: id, split, domain, label, pred.\n"
        "Your task:\n"
        "1) Filter rows where split == 'test' AND domain ∈ {'news','blogs'}.\n"
        "2) Exclude rows whose label == 'neutral'.\n"
        "3) Compute macro-F1 over the remaining classes using:\n"
        "   For each class c in the filtered data, compute\n"
        "     precision_c = TP_c / (TP_c + FP_c)  (treat 0/0 as 0)\n"
        "     recall_c    = TP_c / (TP_c + FN_c)  (treat 0/0 as 0)\n"
        "     F1_c = 2 * precision_c * recall_c / (precision_c + recall_c)  (treat 0/0 as 0)\n"
        "   Macro-F1 is the unweighted mean of F1_c over classes that have at least one true instance in the filtered data.\n"
        "4) Round the final macro-F1 to 4 decimals.\n"
        "Use only the python_expression tool with Python standard library to load and process the CSV, then call submit_answer with the float.\n"
        "Do not print the answer; you must call submit_answer."
    )

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"Running {num_runs} test iterations {execution_mode}...")
    print("=" * 60)

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            expected_answer=expected_answer,
            verbose=False,
            grader=grader,
        )
        for i in range(num_runs)
    ]

    # Run concurrently or sequentially based on the flag
    if concurrent:
        # Process results as they complete
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        # Run sequentially by awaiting each task in order
        results = []
        for task in tasks:
            result = await task
            results.append(result)

    # Count successes
    successes = sum(success for _, success, _ in results)

    # Calculate and display pass rate
    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # Set to True for concurrent execution, False for sequential execution
    asyncio.run(main(concurrent=True))

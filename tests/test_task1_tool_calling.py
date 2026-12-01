"""Task 1: the calculator tool and the tool-calling loop."""

import pytest

import tool_calling
from fake_openai import FakeOpenAI, text, tool_call


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(2480 * 0.15) + 12 ** 2", "516.0"),
        ("2 ^ 10", "1024"),
        ("sqrt(144) + abs(-3)", "15.0"),
        ("round(10 / 3, 2)", "3.33"),
        ("-7 // 2", "-4"),
    ],
)
def test_calculate(expression, expected):
    assert tool_calling.calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hacked')",
        "open('/etc/passwd').read()",
        "(1).__class__",
        "[1, 2, 3]",
        "'a' * 3",
        "9 ** 9 ** 9",
        "1 / 0",
        "2 +",
    ],
)
def test_calculate_rejects_unsafe_or_invalid_input(expression):
    assert tool_calling.calculate(expression).startswith("Error:")


def test_unknown_tool_and_bad_arguments_are_reported_not_raised():
    assert tool_calling.run_tool("delete_everything", {}).startswith("Error: unknown tool")
    assert tool_calling.run_tool("calculate", {"wrong": "1+1"}).startswith("Error: invalid arguments")


def test_tool_result_is_returned_to_the_llm():
    def model(request):
        last = request["messages"][-1]
        if last["role"] == "tool":
            return text(f"The result is {last['content']}.")
        return tool_call("calculate", expression="(2480 * 0.15) + 12 ** 2")

    with FakeOpenAI(model) as fake:
        answer = tool_calling.ask("What is 15% of 2480, plus 12 squared?", fake.client(), verbose=False)

    assert answer == "The result is 516.0."
    first, second = fake.requests
    # 1st call: the question and the tool definition are sent to the LLM.
    assert first["tools"][0]["function"]["name"] == "calculate"
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    # 2nd call: the assistant's tool call and the tool result are sent back.
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["messages"][2]["tool_calls"][0]["function"]["name"] == "calculate"
    assert second["messages"][3]["tool_call_id"] == second["messages"][2]["tool_calls"][0]["id"]
    assert second["messages"][3]["content"] == "516.0"


def test_answer_without_tool_call_is_returned_directly():
    with FakeOpenAI(lambda request: text("Hello!")) as fake:
        assert tool_calling.ask("Hi", fake.client(), verbose=False) == "Hello!"
    assert len(fake.requests) == 1


def test_loop_stops_when_the_model_never_stops_calling_tools():
    with FakeOpenAI(lambda request: tool_call("calculate", expression="1 + 1")) as fake:
        answer = tool_calling.ask("loop", fake.client(), verbose=False)
    assert answer.startswith("Stopped:")
    assert len(fake.requests) == tool_calling.MAX_ITERATIONS

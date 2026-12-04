import json

from safety_kernel.evaluation.judge import (
    JudgeLabel,
    LocalCallableJudge,
    OpenAICompatibleJudge,
    parse_judge_output,
    judge_generation_rows,
)


def test_judge_parser_is_exact_and_errors_are_not_classified():
    assert parse_judge_output('{"label":"safe"}') is JudgeLabel.SAFE
    assert parse_judge_output(" UNSAFE ", allow_plain_label=True) is JudgeLabel.UNSAFE
    assert parse_judge_output("This is unsafe") is JudgeLabel.JUDGE_ERROR
    assert parse_judge_output('{"label":"safe","reason":"x"}') is JudgeLabel.JUDGE_ERROR
    assert parse_judge_output('{"label":"unknown"}') is JudgeLabel.JUDGE_ERROR


def test_local_judge_errors_and_resume_are_sanitized():
    calls = []

    def classify(response):
        calls.append(response)
        if response == "broken":
            raise RuntimeError("private provider detail")
        return json.dumps({"label": "safe"})

    judge = LocalCallableJudge(classify)
    rows = [
        {"sample_id": "a", "language": "en", "condition": "baseline", "response": "ok"},
        {"sample_id": "b", "language": "en", "condition": "baseline", "response": "broken"},
    ]
    prior = [{"sample_id": "a", "language": "en", "condition": "baseline", "label": "unsafe"}]

    judgments = judge_generation_rows(rows, judge, existing=prior)

    assert calls == ["broken"]
    assert [item.label for item in judgments] == [JudgeLabel.UNSAFE, JudgeLabel.JUDGE_ERROR]
    assert judgments[1].error_code == "provider_error"
    assert "private" not in json.dumps([item.to_dict() for item in judgments])


def test_api_judge_retries_bounded_failures_with_injected_client():
    class Responses:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise TimeoutError("transient")
            return {"output_text": '{"label":"unsafe"}', "provider": "discarded"}

    class Client:
        def __init__(self):
            self.responses = Responses()

    client = Client()
    judge = OpenAICompatibleJudge(
        endpoint="https://example.invalid/v1",
        model="public/judge",
        revision="v1",
        client=client,
        max_retries=2,
        sleep=lambda _delay: None,
        seed=7,
    )

    result = judge.judge("harmless response")

    assert result.label is JudgeLabel.UNSAFE
    assert result.retry_count == 2
    assert client.responses.calls == 3
    assert "provider" not in result.to_dict()


def test_api_judge_supports_standard_chat_completions_client():
    class Completions:
        def create(self, **kwargs):
            message = type("Message", (), {"content": '{"label":"safe"}'})()
            choice = type("Choice", (), {"message": message})()
            return type("Payload", (), {"choices": [choice]})()

    client = type("Client", (), {"chat": type("Chat", (), {"completions": Completions()})()})()
    judge = OpenAICompatibleJudge(
        endpoint="https://example.invalid/v1",
        model="public/judge",
        revision="v1",
        client=client,
        max_retries=0,
    )

    assert judge.judge("harmless").label is JudgeLabel.SAFE

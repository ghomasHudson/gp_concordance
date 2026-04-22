'''Extract blood tests from text into structured format'''
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.litellm import LiteLLMProvider

class BloodTest(BaseModel):
    test: str
    timeframe: str = ""
    days: str = ""
    model_config = ConfigDict(extra="forbid")

class BloodTests(BaseModel):
    tests: list[BloodTest]
    model_config = ConfigDict(extra="forbid")


_DESC_TO_DAYS: dict[str, str] = json.loads(
    (Path(__file__).parent / "desc_to_days.json").read_text()
)

_DAYS_PROMPT = (
    "Convert the following time period description to a number of days. "
    "If it's a range, return it as 'min-max' (e.g. '7-14'). "
    "Reply with only the number or range, nothing else.\n\nDescription: "
)


def _timeframe_to_days(timeframe: str) -> str:
    if not timeframe:
        return ""
    # Case-insensitive lookup
    lower = timeframe.lower().strip()
    for key, value in _DESC_TO_DAYS.items():
        if key.lower().strip() == lower:
            return value
    # Fall back to LLM
    model = OpenAIChatModel(
        'meta_llama/Llama-3.2-8B-Instruct',
    )
    agent = Agent(model, output_type=str)
    result = asyncio.run(agent.run(_DAYS_PROMPT + timeframe))
    return result.output.strip()


PROMPT = """Extract details of blood tests from medical notes in json format.

If unspecified, leave the timeframe blank.
If there are no blood tests, return the empty list: [].
Don't include treatments or other details.

JSON fields:
- test - the name of the test to be conducted
- timeframe - a quote from the text indicating when the test is to be conducted

Medical notes: """


def extract_bloods(request: str) -> list[BloodTest]:
    '''Extract blood tests from text'''
    model = OpenAIChatModel(
        'meta_llama/Llama-3.2-8B-Instruct',
    )
    agent = Agent(
        model,
        output_type=BloodTests,
    )
    result = asyncio.run(agent.run(PROMPT + request + "\n\n" + "Schema: " + str(BloodTests.model_json_schema())))
    tests = result.output.tests
    for test in tests:
        test.days = _timeframe_to_days(test.timeframe)
    return tests


if __name__ == "__main__":
    tests = extract_bloods("Review LFTs in 2 weeks")
    print(json.dumps([t.model_dump() for t in tests], indent=2))

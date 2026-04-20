'''Extract blood tests from text into structured format'''
import asyncio
import json

from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent
from pydantic_ai.models.litellm import LiteLLMModel

class BloodTest(BaseModel):
    test: str
    timeframe: str = ""
    model_config = ConfigDict(extra="forbid")

class BloodTests(BaseModel):
    tests: list[BloodTest]
    model_config = ConfigDict(extra="forbid")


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
    agent = Agent(
        # Can use a finetuned model here
        LiteLLMModel("ollama/llama3.2"),
        output_type=BloodTests,
    )
    result = asyncio.run(agent.run(PROMPT + request))
    return result.output.tests


if __name__ == "__main__":
    tests = extract_bloods("Review LFTs in 2 weeks")
    print(json.dumps([t.model_dump() for t in tests], indent=2))

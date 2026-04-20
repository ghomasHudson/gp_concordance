"""Generate a synthetic dataset of hospital discharge summary "Actions for GP" sections."""

import argparse
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.litellm import LiteLLMModel


GENERATION_PROMPT = """\
Generate {batch_size} samples of a hospital discharge summary's "Actions for GP" section.
Each sample should contain a few sentences (1-5) describing followup actions the GP
must do when the patient is discharged back into the community.

These samples should contain a request to conduct a U&E test
(e.g. renal profile, review U+Es, sodium, potassium, creatinine,
eGFR, Na, K) and may contain a requested timeframe and rationale.

Return exactly {batch_size} distinct, realistic samples. Vary the clinical context,
patient conditions, timeframes, and phrasing across samples.
"""


SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. Generate realistic, varied "
    "hospital discharge summary 'Actions for GP' sections for a medical dataset."
)


class DischargeSummaryBatch(BaseModel):
    samples: list[str]


async def generate_batch(agent: Agent, batch_size: int) -> list[str]:
    result = await agent.run(GENERATION_PROMPT.format(batch_size=batch_size))
    return result.output.samples


async def generate_dataset(agent: Agent, num_samples: int, batch_size: int) -> list[dict]:
    samples = []
    batch_num = 0

    while len(samples) < num_samples:
        remaining = num_samples - len(samples)
        current_batch_size = min(batch_size, remaining)
        batch_num += 1
        print(f"Generating batch {batch_num} ({current_batch_size} samples)...")

        batch = await generate_batch(agent, current_batch_size)
        for text in batch:
            samples.append({"id": len(samples) + 1, "actions_for_gp": text})
            if len(samples) >= num_samples:
                break

    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic discharge summary "Actions for GP" dataset.'
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to generate (default: 100)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Samples per API request (default: 10)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sample_dataset.json"),
        help="Output file path (default: sample_dataset.json)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="anthropic/claude-opus-4-6",
        help="LiteLLM model string (default: anthropic/claude-opus-4-6)",
    )
    args = parser.parse_args()

    agent = Agent(
        LiteLLMModel(args.model),
        output_type=DischargeSummaryBatch,
        system_prompt=SYSTEM_PROMPT,
    )

    print(f"Generating {args.num_samples} samples using {args.model}...")
    samples = asyncio.run(generate_dataset(agent, args.num_samples, args.batch_size))

    args.output.write_text(json.dumps(samples, indent=2))
    print(f"Saved {len(samples)} samples to {args.output}")


if __name__ == "__main__":
    main()

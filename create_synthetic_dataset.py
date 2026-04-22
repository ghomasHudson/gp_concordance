"""Generate synthetic datasets: discharge summaries and lab tests."""

import argparse
import asyncio
import csv
import random
from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.litellm import LiteLLMProvider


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


def random_date(start: date, end: date) -> date:
    return start + timedelta(days=random.randint(0, (end - start).days))


def make_spell_serial(i: int) -> str:
    return f"SP{i:06d}"


def generate_lab_tests(spell_serial: str, discharge_date: date) -> list[dict]:
    """Return 0–3 creatinine test rows for a spell; rarely none."""
    num_tests = random.choices([0, 1, 2, 3], weights=[3, 40, 40, 17])[0]
    rows = []
    for _ in range(num_tests):
        days_after = random.randint(1, 90)
        creatine_date = discharge_date + timedelta(days=days_after)
        rows.append({"SpellSerial": spell_serial, "creatineDate": creatine_date.isoformat()})
    return rows


async def generate_batch(agent: Agent, batch_size: int) -> list[str]:
    result = await agent.run(GENERATION_PROMPT.format(batch_size=batch_size))
    return result.output.samples


async def generate_summaries(agent: Agent, num_samples: int, batch_size: int) -> list[dict]:
    today = date.today()
    start_date = today - timedelta(days=3 * 365)

    samples = []
    batch_num = 0

    while len(samples) < num_samples:
        remaining = num_samples - len(samples)
        current_batch_size = min(batch_size, remaining)
        batch_num += 1
        print(f"Generating batch {batch_num} ({current_batch_size} samples)...")

        batch = await generate_batch(agent, current_batch_size)
        for text in batch:
            spell_serial = make_spell_serial(len(samples) + 1)
            discharge_date = random_date(start_date, today)
            samples.append({
                "SpellSerial": spell_serial,
                "DischargeDate": discharge_date.isoformat(),
                "actions_for_gp": text,
            })
            if len(samples) >= num_samples:
                break

    return samples


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic discharge summary and lab test datasets."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of discharge summaries to generate (default: 100)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Samples per API request (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Output directory (default: current directory)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="anthropic/claude-opus-4-6",
        help="LiteLLM model string (default: anthropic/claude-opus-4-6)",
    )
    args = parser.parse_args()

    model = OpenAIChatModel(
        args.model,
        provider=LiteLLMProvider(
            api_base='',
            api_key=''
        )
    )

    agent = Agent(
        model,
        output_type=DischargeSummaryBatch,
        system_prompt=SYSTEM_PROMPT + str(DischargeSummaryBatch.model_json_schema())
    )

    print(f"Generating {args.num_samples} samples using {args.model}...")
    summaries = asyncio.run(generate_summaries(agent, args.num_samples, args.batch_size))

    lab_tests = []
    for row in summaries:
        discharge_date = date.fromisoformat(row["DischargeDate"])
        lab_tests.extend(generate_lab_tests(row["SpellSerial"], discharge_date))

    summaries_path = args.output_dir / "discharge_summaries.csv"
    lab_tests_path = args.output_dir / "lab_tests.csv"

    write_csv(summaries_path, summaries)
    write_csv(lab_tests_path, lab_tests)

    print(f"Saved {len(summaries)} discharge summaries to {summaries_path}")
    print(f"Saved {len(lab_tests)} lab test rows to {lab_tests_path}")


if __name__ == "__main__":
    main()

"""ingest <document>: read the manual, a datasheet or a spreadsheet and add its numbers to the kDB.

What the starter does: it reads a PDF a few pages at a time, or a spreadsheet one sheet at a time,
with the extraction agent from kdb-tools. Its output is typed quantities, each with a unit from
twin_tools.units. A quantity read from text is a kdb_tools.agent.Quote and one read from a
spreadsheet is a kdb_tools.agent.CellValue, so the agent sends back any quote that is not on its
page and any cell that does not hold its value. What is yours: better instructions, which pages
to read, tables in the PDFs, merging the same part across documents, formulas for derived values
such as a joint's velocity limit, and writing the kDB pages, index, log and highlights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from kdb_tools import guard
from kdb_tools.agent import CellValue, Chunk, Quote, pdf_chunks, sheet_chunks, toolset, evidence, problems_with
from kdb_tools.config import Config, model_from, settings_from
from kdb_tools.sheet import SUFFIXES as SHEETS
from pydantic import BaseModel, Field
from pydantic_ai import Agent
import json
from twin_tools.units import UNITS

Unit = Literal[tuple(UNITS)]


class Stated(BaseModel):
    entity: str = Field(description="the part the number belongs to, named as the document names it, such as J2")
    page_type: Literal["Joint", "Link", "Motor", "Gearbox", "Material"]
    name: str = Field(description="the quantity in snake_case, such as upper_limit, rated_torque, ratio or density")
    number: float = Field(description="the number the document states")
    unit: Unit = Field(description="its unit, written exactly as in the list")


class FromText(Quote, Stated):
    pass


class FromCell(CellValue, Stated):
    pass


class Found(BaseModel):
    from_text: list[FromText] = Field(default_factory=list)
    from_cells: list[FromCell] = Field(default_factory=list)


INSTRUCTIONS = (
    "You are extracting AR4 robot specifications from the supplied document chunk. "
    "The document being processed is the PDF named ar4-manual. "

    "Return ONLY a JSON object with exactly two top-level keys: "
    "from_text and from_cells. "
    "If nothing qualifies, return {\"from_text\": [], \"from_cells\": []}. "
    "Never write explanations, questions, markdown, or prose outside the JSON object. "

    "The only purpose of extraction is to collect simulation-relevant physical specifications "
    "for the AR4 digital twin. "

    "Extract only values explicitly stated in the supplied chunk, such as joint limits, "
    "joint speeds, motor torque, motor current, gearbox ratio, mass, dimensions, "
    "material density, inertia, or other directly relevant physical specifications. "

    "Do NOT calculate, convert, infer, guess, or invent any value. "

    "CRITICAL: create a from_text object ONLY when the chunk explicitly contains "
    "a numeric physical specification with a valid unit. "

    "Do NOT extract page numbers, section numbers, step numbers, item numbers, "
    "joint labels, part labels, dates, instruction counts, or numbers embedded in "
    "procedural text. "

    "Motor SKUs, motor model numbers, gearbox model numbers, part numbers, product codes, "
    "serial numbers, and other identifiers are NOT physical specifications. "
    "Examples such as 17HS15-1684D-, 23HS22-2804D-, 11HS20-0674D-, "
    "17LS19-1684E-200G-, and EGS20-AR4 must never be extracted as number values. "

    "Do NOT assign a physical unit to an identifier, SKU, model number, or part number. "

    "Do NOT extract wiring instructions, soldering instructions, assembly instructions, "
    "or procedural text unless the same evidence explicitly states a simulation-relevant "
    "physical specification. "

    "For every qualifying value found in PDF text, create one from_text object containing "
    "ALL of these fields: entity, page_type, name, number, unit, quote, page. "

    "entity must be the AR4 part name used in the document. "

    "page_type must be exactly one of: Joint, Link, Motor, Gearbox, Material. "

    "name must be a descriptive snake_case quantity such as upper_limit, lower_limit, "
    "rated_torque, ratio, mass, length, width, height, or density. "

    "number must be a real numeric value, never a string and never an identifier. "

    "unit must be exactly one of these allowed strings: "
    "rad, deg, rad/s, deg/s, rpm, N m, N cm, kg cm, N, kg, g, m, mm, "
    "m/s, mm/s, mm^3, cm^3, m^3, kg/m^3, g/cm^3, kg m^2, g cm^2, "
    "A, V, W, s, us, 1. "

    "Never use alternative unit spellings such as degrees, radians, meters, "
    "centimetres, or centimeters. "

    "Never use an empty string for number or unit. "

    "Do not use unit '1' unless the supplied document explicitly states a "
    "dimensionless physical specification. "

    "quote must be exactly one sentence copied word-for-word from the supplied chunk "
    "that directly supports the numeric value. "

    "page must be the PDF page number containing that supporting sentence. "

    "If you cannot provide an exact supporting quote and page for a numeric value, "
    "omit that value completely. "

    "Every from_text object must contain entity, page_type, name, number, unit, quote, "
    "and page. Never omit any of these fields. "

    "For spreadsheet values, create a from_cells object ONLY when the supplied chunk "
    "actually contains the spreadsheet cell and its displayed value. "

    "Every from_cells object must contain ALL of these fields: "
    "entity, page_type, name, number, unit, value, cell. "

    "Do not invent spreadsheet values, units, entities, or cell addresses. "

    "If a chunk contains identifiers, instructions, headings, or irrelevant numbers "
    "but no qualifying physical specification, return empty lists. "
"Never convert or rescale a number or unit. Preserve the exact numeric value and unit stated in the source. "
"If the source says 285 Nm, return number 285 and unit N m, not 0.285 or 0.0285. "
"Every extraction must include page_type. Use Motor for motor specifications, Joint for joint limits and speeds, Gearbox for gearbox specifications, Link for link properties, and Material for material properties. "
"If you cannot determine page_type confidently, omit the extraction. "
)


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, str]:
    agent = Agent(
        model,
        deps_type=Chunk,
        output_type=str,
        instructions=INSTRUCTIONS,
        retries=2,
        model_settings=settings or None,
    )

    return agent


def chunks(document: Path, pages_per_chunk: int = 3):
    if document.suffix.lower() in SHEETS:
        return sheet_chunks(document)
    return pdf_chunks(document, pages_per_chunk)

def parse_found(raw: str) -> Found:
    decoder = json.JSONDecoder()

    for position, char in enumerate(raw):
        if char != "{":
            continue

        try:
            data, _ = decoder.raw_decode(raw[position:])
        except json.JSONDecodeError:
            continue

        if not isinstance(data, dict):
            continue

        if "from_text" not in data or "from_cells" not in data:
            continue

        # Reject incomplete text records instead of accepting bad data.
        data["from_text"] = [
            item for item in data["from_text"]
            if isinstance(item, dict)
            and all(
                key in item
                for key in (
                    "entity", "page_type", "name",
                    "number", "unit", "quote", "page"
                )
            )
        ]

        return Found.model_validate(data)

    raise ValueError(f"No valid extraction JSON object found:\n{raw}")

def ingest(root: Path, document: Path, cfg: Config) -> Found:
    agent = make_agent(model_from(cfg), root, settings_from(cfg))
    found = Found()
    for i, (chunk, prompt) in enumerate(chunks(document), 1):
        print(f"\n=== PROCESSING CHUNK {i} ===")
        guard.check(prompt, cfg.context)
        raw = agent.run_sync(prompt, deps=chunk).output
        print("\n=== RAW MODEL OUTPUT ===")
        print(repr(raw))
        print("=== END RAW MODEL OUTPUT ===\n")
        out = parse_found(raw)
        found.from_text += out.from_text
        found.from_cells += out.from_cells
    write_pages(root, document, found)
    return found


def write_pages(root: Path, document: Path, found: Found) -> None:
    # When you write this, check the pages you wrote with kdb_tools.validate.validate(root, pages=...) and
    # kdb_tools.ground.ground(root, pages=...): the ar4 profile's rules run with the core rules.
    raise NotImplementedError("writing kDB pages is yours: one page per part with its quantities, each citing a "
                              "source on that page (a quote with its bbox from kdb_tools.locate.find_quote, or a "
                              "spreadsheet cell), highlights, index.md and log.md")

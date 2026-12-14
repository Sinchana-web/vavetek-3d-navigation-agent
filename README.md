# VAVETEK 3D Navigation Agent

Python command-line AI agent assignment: plan and validate routes for a virtual drone in a bounded 3D scene.

## Assignment materials

- `VAVETEK_Applicant_Assignment.pdf` — original assignment brief (upload separately if not present).
- `VAVETEK_Applicant_Assignment.docx` — editable copy of the brief (upload separately if not present).
- `schema/result.schema.json` — required output JSON schema.
- `datasets/` — public test scenes A, B and C.
- `examples/sample_result_case_a.json` — illustrative sample output.

## Implementation status

This repository currently contains the assignment inputs and reference output. The Python agent implementation, tests, run instructions and execution logs are to be added next.

## Core design requirement

Use the LLM to interpret requests and orchestrate deterministic tools. Geometry, route length, obstacle clearance, collision checks, bounds checks and route ranking must be computed and validated in Python, not guessed by the LLM.

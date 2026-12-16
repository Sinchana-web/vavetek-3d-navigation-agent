import fs from "node:fs";
import path from "node:path";
import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";

const schemaPath = path.resolve(process.cwd(), "schema", "result.schema.json");
const rawSchema = JSON.parse(fs.readFileSync(schemaPath, "utf-8"));

const ajv = new Ajv2020({ allErrors: true, strict: false });
addFormats(ajv);

const validateFn = ajv.compile(rawSchema);

export function getResultSchema(): Record<string, unknown> {
  return rawSchema;
}

export function validateResultAgainstSchema(result: unknown): {
  valid: boolean;
  errors: string[];
} {
  const ok = validateFn(result);
  if (ok) {
    return { valid: true, errors: [] };
  }
  const errors = (validateFn.errors ?? []).map(
    (e) => `${e.instancePath || "/"} ${e.message ?? "validation error"}`
  );
  return { valid: false, errors };
}

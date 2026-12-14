/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {Schema, Type} from '@google/genai';
import {z} from 'zod';

/** Convert the input accepted by the validator into Gemini tool parameters. */
export function zod4ObjectToSchema(parameters: z.ZodObject): Schema {
  // Input mode keeps defaulted arguments optional for model callers.
  const input = z.toJSONSchema(parameters, {
    io: 'input',
    override({zodSchema, jsonSchema}) {
      // ADK unwraps these wrappers before reading descriptions. Emitting
      // wrapper metadata changes the serialized model prompt.
      if (
        zodSchema instanceof z.ZodOptional ||
        zodSchema instanceof z.ZodDefault
      ) {
        const inner = zodSchema.unwrap();
        if (inner instanceof z.ZodType && inner.description)
          jsonSchema.description = inner.description;
        else delete jsonSchema.description;
      }
      // Zod 4 also emits internal validation patterns alongside the format.
      if (jsonSchema.format === 'email' || jsonSchema.format === 'uuid')
        delete jsonSchema.pattern;
    },
  });
  return toGeminiSchema(input);
}

function toGeminiSchema(input: z.core.JSONSchema.JSONSchema | boolean): Schema {
  if (input === true) return {};
  if (input === false) throw new Error('Unsupported always-false tool schema');
  if (input.$ref) {
    throw new Error('Recursive tool parameters are not supported');
  }
  const result: Schema = {};
  // Preserve ADK key order for providers that cache the serialized tools.
  if (input.type !== 'object' && input.description !== undefined)
    result.description = input.description;
  if (Array.isArray(input.type)) {
    result.anyOf = input.type.map((type) =>
      type === 'null'
        ? {type: Type.NULL}
        : toGeminiSchema({...input, type, description: undefined}),
    );
    return result;
  }
  if (input.type)
    result.type = Type[input.type.toUpperCase() as keyof typeof Type];
  if (input.enum) result.enum = input.enum.map(String);
  if (input.const !== undefined && input.const !== null)
    result.enum = [String(input.const)];
  if (input.anyOf) result.anyOf = input.anyOf.map(toGeminiSchema);
  if (input.type === 'object') {
    result.properties = Object.fromEntries(
      Object.entries(input.properties ?? {}).map(([key, value]) => [
        key,
        toGeminiSchema(value),
      ]),
    );
    result.required = input.required ?? [];
    if (input.description !== undefined) result.description = input.description;
  }
  if (input.items && !Array.isArray(input.items))
    result.items = toGeminiSchema(input.items);
  for (const key of [
    'minLength',
    'maxLength',
    'minItems',
    'maxItems',
  ] as const) {
    if (input[key] !== undefined) result[key] = String(input[key]);
  }
  // Zod 4 emits implicit safe-integer bounds even for an unconstrained int.
  if (input.minimum !== undefined && input.minimum !== Number.MIN_SAFE_INTEGER)
    result.minimum = input.minimum;
  if (input.maximum !== undefined && input.maximum !== Number.MAX_SAFE_INTEGER)
    result.maximum = input.maximum;
  if (input.format) result.format = input.format;
  if (input.pattern) result.pattern = input.pattern;
  if (input.default !== undefined) result.default = input.default;
  return result;
}

/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {Schema, Type} from '@google/genai';
import {z} from 'zod';
import type {ZodObject as LegacyObject, ZodTypeAny} from 'zod/v3';

import {zod4ObjectToSchema} from './zod4_to_schema.js';

export type ToolZodObject = z.ZodObject | LegacyObject<any>;

// Older callers can supply a schema from their own Zod 3 installation.
// Do not import a second validator at runtime or rely on package identity.
export function isZodObject(obj: unknown): obj is ToolZodObject {
  if (obj instanceof z.ZodObject) return true;
  if (!obj || typeof obj !== 'object') return false;
  const candidate = obj as Partial<LegacyObject<any>>;
  return candidate._def?.typeName === 'ZodObject' &&
      typeof candidate.parse === 'function';
}

export function zodObjectToSchema(schema: ToolZodObject): Schema {
  if (!isZodObject(schema)) throw new Error('Expected a ZodObject');
  if (schema instanceof z.ZodObject) return zod4ObjectToSchema(schema);
  return legacyObjectToSchema(schema);
}

// Zod 3 compatibility for callers that have not migrated yet.
function parseZodType(zodType: ZodTypeAny): Schema|undefined {
  const def = zodType._def;
  if (!def) {
    return {};
  }
  const description = def.description;
  const result: Schema = {};
  if (description) result.description = description;

  const returnResult = (result: Schema) => {
    if (result.description === undefined) {
      delete result.description;
    }
    return result;
  };

  switch (def.typeName) {
    case 'ZodString':
      result.type = Type.STRING;
      for (const check of def.checks || []) {
        if (check.kind === 'min')
          result.minLength = check.value.toString();
        else if (check.kind === 'max')
          result.maxLength = check.value.toString();
        else if (check.kind === 'email')
          result.format = 'email';
        else if (check.kind === 'uuid')
          result.format = 'uuid';
        else if (check.kind === 'url')
          result.format = 'uri';
        else if (check.kind === 'regex')
          result.pattern = check.regex.source;
      }
      return returnResult(result);

    case 'ZodNumber':
      result.type = Type.NUMBER;
      for (const check of def.checks || []) {
        if (check.kind === 'min')
          result.minimum = check.value;
        else if (check.kind === 'max')
          result.maximum = check.value;
        else if (check.kind === 'int')
          result.type = Type.INTEGER;
      }
      return returnResult(result);

    case 'ZodBoolean':
      result.type = Type.BOOLEAN;
      return returnResult(result);

    case 'ZodArray':
      result.type = Type.ARRAY;
      result.items = parseZodType(def.type);
      if (def.minLength) result.minItems = def.minLength.value.toString();
      if (def.maxLength) result.maxItems = def.maxLength.value.toString();
      return returnResult(result);

    case 'ZodObject': {
      const nestedSchema = legacyObjectToSchema(zodType as LegacyObject<any>);
      return nestedSchema as Schema;
    }

    case 'ZodLiteral':
      if (def.value === null) return {...result, type: Type.NULL};
      const literalType = typeof def.value;
      result.enum = [def.value.toString()];

      if (literalType === 'string') {
        result.type = Type.STRING;
      } else if (literalType === 'number') {
        result.type = Type.NUMBER;
      } else if (literalType === 'boolean') {
        result.type = Type.BOOLEAN;
      } else {
        throw new Error(`Unsupported ZodLiteral value type: ${literalType}`);
      }

      return returnResult(result);

    case 'ZodEnum':
      result.type = Type.STRING;
      result.enum = def.values;
      return returnResult(result);

    case 'ZodNativeEnum':
      result.type = Type.STRING;
      result.enum = Object.values(def.values);
      return returnResult(result);

    case 'ZodUnion':
      result.anyOf = def.options.map(parseZodType);
      return returnResult(result);

    case 'ZodOptional':
      return parseZodType(def.innerType);
    case 'ZodNullable':
      const nullableInner = parseZodType(def.innerType);
      return nullableInner ?
          returnResult({
            anyOf: [nullableInner, {type: Type.NULL}],
            ...(description && {description})
          }) :
          returnResult({type: Type.NULL, ...(description && {description})});
    case 'ZodDefault':
      const defaultInner = parseZodType(def.innerType);
      if (defaultInner) defaultInner.default = def.defaultValue();
      return defaultInner;
    case 'ZodBranded':
      return parseZodType(def.type);
    case 'ZodReadonly':
      return parseZodType(def.innerType);
    case 'ZodNull':
      result.type = Type.NULL;
      return returnResult(result);
    case 'ZodAny':
    case 'ZodUnknown':
      return returnResult({...(description && {description})});
    default:
      throw new Error(`Unsupported Zod type: ${def.typeName}`);
  }
}

function legacyObjectToSchema(schema: LegacyObject<any>): Schema {
  const shape = schema.shape;
  const properties: Record<string, Schema> = Object.create(null);
  const required: string[] = [];

  for (const key of Object.keys(shape)) {
    const fieldSchema = shape[key];
    const parsedField = parseZodType(fieldSchema);
    if (parsedField) {
      properties[key] = parsedField;
    }

    const kind = fieldSchema._def.typeName;
    if (kind !== 'ZodOptional' && kind !== 'ZodDefault') {
      required.push(key);
    }
  }

  return {
    type: Type.OBJECT,
    properties,
    required: required.length > 0 ? required : [],
    ...(schema._def.description ? {description: schema._def.description} : {}),
  };
}

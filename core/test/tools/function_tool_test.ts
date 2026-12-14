/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {FunctionTool, ToolContext} from '@paean-ai/adk';
import {Type} from '@google/genai';
import {z} from 'zod';
import {z as legacy} from 'zod/v3';

describe('FunctionTool', () => {
  let emptyContext: ToolContext;
  beforeEach(() => {
    emptyContext = {} as ToolContext;
  });

  for (const [version, parameters] of [
    ['v4', z.object({
      title: z.string().min(1).describe('Title'),
      mode: z.enum(['full', 'brief']).default('brief'),
    })],
    ['v3', legacy.object({
      title: legacy.string().min(1).describe('Title'),
      mode: legacy.enum(['full', 'brief']).default('brief'),
    })],
  ] as const) {
    it(`declares and validates Zod ${version} parameters before execution`, async () => {
      let calls = 0;
      const tool = new FunctionTool({
        name: 'summarize',
        description: 'Summarize a document',
        parameters,
        execute: ({mode}) => {
          calls++;
          return mode;
        },
      });
      expect(tool._getDeclaration().parameters).toEqual({
        type: Type.OBJECT,
        properties: {
          title: {description: 'Title', type: Type.STRING, minLength: '1'},
          mode: {type: Type.STRING, enum: ['full', 'brief'], default: 'brief'},
        },
        required: ['title'],
      });
      await expect(tool.runAsync({args: {title: ''}, toolContext: emptyContext}))
          .rejects.toThrow('summarize');
      expect(calls).toBe(0);
      expect(await tool.runAsync({
        args: {title: 'Example'}, toolContext: emptyContext,
      })).toBe('brief');
      expect(calls).toBe(1);
    });
  }

  it('preserves nested input constraints and optional argument metadata', () => {
    const tool = new FunctionTool({
      name: 'lookup',
      description: 'Look up items',
      parameters: z.object({
        items: z.array(z.object({id: z.string().min(1)})).min(1),
        count: z.number().int().describe('Count').optional(),
        mode: z.enum(['a', 'b']).default('a').describe('Wrapper metadata'),
      }),
      execute: () => 'ok',
    });
    expect(tool._getDeclaration().parameters).toEqual({
      type: Type.OBJECT,
      required: ['items'],
      properties: {
        items: {
          type: Type.ARRAY, minItems: '1',
          items: {
            type: Type.OBJECT,
            properties: {id: {type: Type.STRING, minLength: '1'}},
            required: ['id'],
          },
        },
        count: {description: 'Count', type: Type.INTEGER},
        mode: {type: Type.STRING, enum: ['a', 'b'], default: 'a'},
      },
    });
  });

  it('preserves native Gemini parameters', () => {
    const parameters = {type: Type.OBJECT, properties: {id: {type: Type.STRING}}};
    const tool = new FunctionTool({
      name: 'native',
      description: 'Native schema',
      parameters,
      execute: () => 'ok',
    });
    expect(tool._getDeclaration().parameters).toBe(parameters);
  });

  it('computes the correct declaration', async () => {
    const addTool = new FunctionTool({
      name: 'add',
      description: 'Adds two numbers.',
      parameters: z.object({
        a: z.number(),
        b: z.number(),
      }),
      execute: async ({a, b}) => {
        return a + b;
      },
    });

    const declaration = addTool._getDeclaration();
    expect(declaration.name).toEqual('add');
    expect(declaration.description).toEqual('Adds two numbers.');
    expect(declaration.parameters).toEqual({
      type: Type.OBJECT,
      properties: {
        a: {type: Type.NUMBER},
        b: {type: Type.NUMBER},
      },
      required: ['a', 'b'],
    });
  });

  it('works with named functions', async () => {
    async function add({a, b}: {a: number, b: number}) {
      return a + b;
    }

    const addTool = new FunctionTool({
      description: 'Adds two numbers.',
      parameters: z.object({
        a: z.number(),
        b: z.number(),
      }),
      execute: add,
    });

    const result =
        await addTool.runAsync({args: {a: 1, b: 2}, toolContext: emptyContext});
    expect(result).toEqual(3);
  });

  it('works with lambda functions', async () => {
    const addTool = new FunctionTool({
      name: 'add',
      description: 'Adds two numbers.',
      parameters: z.object({
        a: z.number(),
        b: z.number(),
      }),
      execute: async ({a, b}) => {
        return a + b;
      },
    });
    const result =
        await addTool.runAsync({args: {a: 1, b: 2}, toolContext: emptyContext});
    expect(result).toEqual(3);
  });

  it('works with a static method from a class', async () => {
    class Calculator {
      static add({a, b}: {a: number, b: number}) {
        return a + b;
      }
    }

    const addTool = new FunctionTool({
      name: 'add',
      description: 'Adds two numbers.',
      parameters: z.object({
        a: z.number(),
        b: z.number(),
      }),
      execute: Calculator.add,
    });

    const result =
        await addTool.runAsync({args: {a: 1, b: 2}, toolContext: emptyContext});
    expect(result).toEqual(3);
  });

  it('works with an stateful instance method from an object', async () => {
    class Counter {
      count = 0;
      incrementBy({a}: {a: number}) {
        this.count += a;
        return this.count;
      }
    }

    const counter = new Counter();
    const addTool = new FunctionTool({
      name: 'incrementBy',
      description: 'Increments a counter by the given number.',
      parameters: z.object({a: z.number()}),
      execute: counter.incrementBy.bind(counter),
    });

    const result =
        await addTool.runAsync({args: {a: 1}, toolContext: emptyContext});
    expect(result).toEqual(1);
    expect(counter.count).toEqual(1);

    const result2 =
        await addTool.runAsync({args: {a: 2}, toolContext: emptyContext});
    expect(result2).toEqual(3);
    expect(counter.count).toEqual(3);
  });

  it('works with default values', async () => {
    const addTool = new FunctionTool({
      name: 'add',
      description: 'Adds two numbers.',
      parameters: z.object({
        a: z.number(),
        b: z.number().default(2),
      }),
      execute: async ({a, b}) => {
        return a + b;
      },
    });
    const result =
        await addTool.runAsync({args: {a: 1}, toolContext: emptyContext});
    expect(result).toEqual(3);
  });

  it('works with optional values', async () => {
    const addTool = new FunctionTool({
      name: 'add',
      description: 'Adds two numbers.',
      parameters: z.object({
        a: z.number(),
        b: z.number().optional(),
      }),
      execute: async ({a, b}) => {
        return b ? a + b : a;
      },
    });
    const result =
        await addTool.runAsync({args: {a: 1}, toolContext: emptyContext});
    expect(result).toEqual(1);

    const result2 =
        await addTool.runAsync({args: {a: 1, b: 2}, toolContext: emptyContext});
    expect(result2).toEqual(3);
  });

  it('works with array values', async () => {
    const concatStringTool = new FunctionTool({
      name: 'concat_string',
      description: 'Concatenates an array of strings.',
      parameters: z.object({
        strings: z.array(z.string()),
      }),
      execute: async ({strings}) => {
        return strings.join(',');
      },
    });
    const result = await concatStringTool.runAsync(
        {args: {strings: ['a', 'b', 'c']}, toolContext: emptyContext});
    expect(result).toEqual('a,b,c');
  });
});

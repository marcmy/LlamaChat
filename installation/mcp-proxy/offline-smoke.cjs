'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { test } = require('node:test');
const Ajv = require('ajv');
const { Server } = require('@modelcontextprotocol/sdk/server/index.js');
const { StdioServerTransport } = require('@modelcontextprotocol/sdk/server/stdio.js');
const { Client } = require('@modelcontextprotocol/sdk/client/index.js');
const { StdioClientTransport } = require('@modelcontextprotocol/sdk/client/stdio.js');
const { ListToolsRequestSchema, CallToolRequestSchema } = require('@modelcontextprotocol/sdk/types.js');

const fixtures = [
  {
    name: 'echo-legacy',
    description: 'Echo a string with a draft-07 schema.',
    inputSchema: {
      type: 'object', properties: { value: { type: 'string' } },
      required: ['value'], additionalProperties: false
    }
  },
  {
    name: 'echo-modern',
    description: 'Echo a one-item tuple with a draft-2020-12 schema.',
    inputSchema: {
      $schema: 'https://json-schema.org/draft/2020-12/schema',
      type: 'object',
      properties: {
        value: { type: 'array', prefixItems: [{ type: 'integer' }], minItems: 1, items: false }
      },
      required: ['value'], additionalProperties: false
    }
  }
];

async function runFixture() {
  const server = new Server({ name: 'offline-echo', version: '1' }, { capabilities: { tools: {} } });
  server.setRequestHandler(ListToolsRequestSchema, async () => ({ tools: fixtures }));
  server.setRequestHandler(CallToolRequestSchema, async ({ params }) => ({
    content: [{ type: 'text', text: JSON.stringify(params.arguments.value) }]
  }));
  await server.connect(new StdioServerTransport());
}

if (process.argv[2] === '--fixture') {
  // Invoked as a local stdio MCP peer; no network, browser, or real API keys.
  runFixture().catch(error => { console.error(error.message); process.exitCode = 1; });
} else {
  test('AJV honors the configured regular-expression engine for data-driven patterns', () => {
    const patterns = [];
    const trackedPattern = (pattern, flags) => {
      patterns.push(pattern);
      return new RegExp(pattern, flags);
    };
    trackedPattern.code = 'trackedPattern';
    const ajv = new Ajv({ $data: true, code: { regExp: trackedPattern } });
    const validate = ajv.compile({
      type: 'object',
      properties: {
        pattern: { type: 'string' },
        value: { type: 'string', pattern: { $data: '1/pattern' } }
      },
      required: ['pattern', 'value']
    });
    // Harmless inputs only: verify CVE-2025-69873's fixed code path, not a DoS payload.
    assert.equal(validate({ pattern: '^ok$', value: 'ok' }), true);
    assert.equal(validate({ pattern: '^ok$', value: 'no' }), false);
    assert.deepEqual(patterns, ['^ok$', '^ok$']);
  });

  test('proxy stdio discovery, description, execution and schema validation', { timeout: 30000 }, async () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'mcp-proxy-test-'));
    const upstreams = path.join(directory, 'fixture.json');
    const client = new Client({ name: 'offline-smoke', version: '1' });
    try {
      fs.writeFileSync(upstreams, JSON.stringify({
        mcpServers: {
          fixture: { command: process.execPath, args: [__filename, '--fixture'], cwd: directory }
        }
      }));
      await client.connect(new StdioClientTransport({
        command: process.execPath,
        args: [require.resolve('./proxy.cjs'), 'fixture'],
        cwd: directory,
        env: {
          MCP_PROXY_UPSTREAMS_FILE: upstreams,
          MCP_PROXY_ARTIFACT_DIR: path.join(directory, 'artifacts')
        }
      }));
      const call = async (name, args, isError = false) => {
        const result = await client.callTool({ name, arguments: args }, undefined, { timeout: 5000 });
        assert.equal(Boolean(result.isError), isError, name + ': ' + result.content[0].text);
        return result.content[0].text;
      };
      assert.deepEqual((await client.listTools()).tools.map(tool => tool.name).sort(),
        ['describe', 'execute', 'page', 'search']);
      const inventory = JSON.parse(await call('search', { query: '*' }));
      assert.equal(inventory.total, 2);
      assert.deepEqual(inventory.tools.map(tool => tool.name).sort(), ['echo-legacy', 'echo-modern']);
      const description = JSON.parse(await call('describe', { name: 'echo-modern' }));
      assert.equal(description.inputSchema.$schema, fixtures[1].inputSchema.$schema);
      assert.deepEqual(JSON.parse(await call('execute', {
        name: 'echo-legacy', input: { value: 'hello' }
      })), 'hello');
      assert.deepEqual(JSON.parse(await call('execute', {
        name: 'echo-modern', input: { value: [7] }
      })), [7]);
      assert.match(await call('execute', { name: 'echo-legacy', input: {} }, true), /required property/);
      assert.match(await call('execute', {
        name: 'echo-modern', input: { value: [7, 8] }
      }, true), /must NOT have more than 1 items/);
      assert.match(await call('execute', { name: 'missing', input: {} }, true), /Unknown tool/);
    } finally {
      try { await client.close(); }
      finally { fs.rmSync(directory, { recursive: true, force: true }); }
    }
  });
}

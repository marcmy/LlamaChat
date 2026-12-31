// Puts the Windows package together: node pack.mjs --engine <bin of the engine build> --cuda <bin of the CUDA build>
//   --libomp <libomp.dll of that compiler> --cuda-kit <CUDA toolkit> --node-license <file> --out <folder> [--version x]. Build the page and ui/lib/harness first.
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import path from 'node:path';

const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const at = argv.indexOf(`--${name}`);
  if (at >= 0) return argv[at + 1];
  if (fallback === undefined) throw new Error(`--${name} is missing`);
  return fallback;
};
const REPO = path.resolve(import.meta.dirname, '..', '..');
const INSTALL = path.join(REPO, 'installation');
const engine = arg('engine');
const cuda = arg('cuda');
const version = arg('version', 'test');
const cudaKit = arg('cuda-kit', process.env.CUDA_PATH);
const vs = arg('vc-redist', 'C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Redist/MSVC');
const top = path.join(arg('out'), 'LlamaChat');
if (existsSync(top)) throw new Error(`${top} exists already`);
const app = path.join(top, 'app', 'installation');
const licenses = path.join(top, 'licenses');
for (const d of [app, licenses, path.join(app, 'node'), path.join(top, 'models')]) mkdirSync(d, { recursive: true });

const copy = (from, to) => { mkdirSync(path.dirname(to), { recursive: true }); cpSync(from, to, { recursive: true }); };
const pick = (dir, test) => readdirSync(dir).filter((n) => test.test(n)).map((n) => path.join(dir, n));
const into = (dir, files) => files.forEach((f) => copy(f, path.join(dir, path.basename(f))));

// engine: only the server and what it loads
into(app, pick(engine, /^(llama-server\.exe|llama-server-impl\.dll|llama-common\.dll|llama\.dll|mtmd\.dll|ggml(-base)?\.dll|ggml-cpu-.*\.dll)$/));
copy(arg('libomp'), path.join(app, 'libomp.dll'));
into(app, pick(cuda, /^ggml-cuda\.dll$/));
into(app, pick(path.join(cudaKit, 'bin', 'x64'), /^(cudart64|cublas64|cublasLt64)_\d+\.dll$/));
const redist = readdirSync(vs).filter((d) => /^\d+\.\d+\.\d+$/.test(d)).sort().map((d) => path.join(vs, d, 'x64')).filter(existsSync).at(-1);
for (const d of pick(redist, /\.(CRT|OpenMP)$/)) into(app, pick(d, /^(msvcp140.*|vcruntime140.*|vcomp140)\.dll$/));

// page, agent, and the parts of the page's source the agent shares, found by following its imports
copy(path.join(REPO, 'ui/apps/chat/dist'), path.join(app, 'custom-ui'));
const seen = new Set();
const follow = (file) => {
  if (seen.has(file)) return;
  seen.add(file);
  copy(file, path.join(top, 'app', path.relative(REPO, file)));
  for (const [, spec] of readFileSync(file, 'utf8').matchAll(/(?:from|import)\s*\(?\s*['"](\.[^'"]+)['"]/g)) follow(path.resolve(path.dirname(file), spec));
};
for (const entry of readdirSync(path.join(INSTALL, 'agent-service/src'), { recursive: true })) {
  const file = path.join(INSTALL, 'agent-service/src', entry);
  if (statSync(file).isFile()) follow(file);
}
into(path.join(app, 'agent-service'), pick(path.join(INSTALL, 'agent-service'), /^(package\.json|SECURITY\.md)$/));
writeFileSync(path.join(top, 'app/ui/lib/harness/package.json'), '{ "type": "module" }\n');
into(app, ['agent-service.ps1', 'process-guard.ps1', 'release/start.ps1', 'release/page-defaults.json'].map((n) => path.join(INSTALL, n)));
copy(process.execPath, path.join(app, 'node', 'node.exe'));
into(top, ['LlamaChat.cmd', 'README.txt'].map((n) => path.join(INSTALL, 'release', n)));

// licences
copy(path.join(REPO, 'LICENSE'), path.join(licenses, 'llama.cpp-LICENSE.txt'));
into(licenses, pick(path.join(REPO, 'licenses'), /^LICENSE/));
copy(path.join(INSTALL, 'LICENSE-LLVM-OpenMP'), path.join(licenses, 'LLVM-OpenMP-LICENSE.txt'));
copy(path.join(cudaKit, 'EULA.txt'), path.join(licenses, 'NVIDIA-CUDA-EULA.txt'));
copy(arg('node-license'), path.join(licenses, 'Node.js-LICENSE.txt'));
copy(arg('boringssl-license', path.join(engine, '../_deps/boringssl-src/LICENSE')), path.join(licenses, 'BoringSSL-LICENSE.txt'));
const texts = new Map();
const collect = (dir) => {
  if (!existsSync(dir)) return;
  for (const n of readdirSync(dir)) {
    const p = path.join(dir, n);
    if (n.startsWith('@')) { collect(p); continue; }
    if (!existsSync(path.join(p, 'package.json'))) continue;
    const { name, version: v, license } = JSON.parse(readFileSync(path.join(p, 'package.json'), 'utf8'));
    const file = readdirSync(p).find((f) => /^(licen[sc]e|copying)/i.test(f) && statSync(path.join(p, f)).isFile());
    texts.set(`${name} ${v} (${typeof license === 'string' ? license : 'see text'})`, file ? readFileSync(path.join(p, file), 'utf8').trim() : '');
    collect(path.join(p, 'node_modules'));
  }
};
for (const d of ['ui/apps/chat', 'ui/lib/ui', 'ui/lib/harness']) collect(path.join(REPO, d, 'node_modules'));
writeFileSync(path.join(licenses, 'chat-page-packages.txt'), 'Packages the chat page is built with, with their licences.\n\n' + [...texts].sort().map(([k, t]) => `${'='.repeat(70)}\n${k}\n\n${t}\n`).join('\n'));

const commit = execFileSync('git', ['-C', REPO, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
const service = /SERVICE_VERSION = '([^']+)'/.exec(readFileSync(path.join(INSTALL, 'agent-service/src/types.ts'), 'utf8'))[1];
writeFileSync(path.join(top, 'VERSION.txt'), `LlamaChat ${version}\r\nsource ${commit}\r\nagent ${service}\r\nnode ${process.version}\r\n`);
writeFileSync(path.join(top, 'models', 'Put .gguf model files here.txt'), 'Then start LlamaChat again.\r\n');
console.log(readFileSync(path.join(top, 'VERSION.txt'), 'utf8') + `agent files ${seen.size}`);

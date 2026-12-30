const http = require('http');
const fs = require('fs').promises;
const path = require('path');

// This file is used for testing wasm build from emscripten
// Example build command:
// emcmake cmake -B build-wasm -DGGML_WEBGPU=ON -DLLAMA_OPENSSL=OFF
// cmake --build build-wasm --target test-backend-ops -j

const PORT = 8080;
const HOST = '127.0.0.1';
const STATIC_DIR = path.join(__dirname, '../build-wasm/bin');
console.log(`Serving static files from: ${STATIC_DIR}`);

const mimeTypes = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.json': 'application/json',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
};

function requestError(code) {
  return Object.assign(new Error(code), { code });
}

function decodeRequestPath(url) {
  const rawPath = (url ?? '').split('?', 1)[0];
  let pathname;
  try {
    pathname = decodeURIComponent(rawPath);
  } catch {
    throw requestError('BAD_REQUEST');
  }
  if (!rawPath.startsWith('/') || pathname.startsWith('//') ||
      pathname.includes('\\') || pathname.includes('\0') ||
      (process.platform === 'win32' && pathname.includes(':'))) {
    throw requestError('BAD_REQUEST');
  }
  if (pathname.split('/').includes('..')) {
    throw requestError('FORBIDDEN');
  }
  return pathname;
}

// Check both the lexical path and the resolved path before using the candidate.
// The build directory is owned by the local user and should not be modified by
// untrusted writers while this development server is running.
async function resolveWithinRoot(root, candidate) {
  const prefix = root.endsWith(path.sep) ? root : root + path.sep;
  const normalized = path.resolve(candidate);
  if (normalized === root) return root;
  if (!normalized.startsWith(prefix)) throw requestError('FORBIDDEN');

  const resolved = await fs.realpath(normalized);
  if (resolved === root) return root;
  if (!resolved.startsWith(prefix)) throw requestError('FORBIDDEN');
  return resolved;
}

function escapeHtml(value) {
  return value.replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

async function generateDirListing(root, dirPath, reqPath) {
  const parts = reqPath.split('/').filter(part => part && part !== '.').map(encodeURIComponent);
  const baseUrl = parts.length ? '/' + parts.join('/') + '/' : '/';
  const files = await fs.readdir(dirPath);
  let html = `
    <!DOCTYPE html>
    <html>
    <head>
      <title>Directory Listing</title>
      <style>
        body { font-family: Arial, sans-serif; padding: 20px; }
        ul { list-style: none; padding: 0; }
        li { margin: 5px 0; }
        a { text-decoration: none; color: #0066cc; }
        a:hover { text-decoration: underline; }
      </style>
    </head>
    <body>
      <h1>Directory: ${escapeHtml(reqPath)}</h1>
      <ul>
  `;

  if (parts.length) {
    const parent = parts.length > 1 ? '/' + parts.slice(0, -1).join('/') + '/' : '/';
    html += `<li><a href="${escapeHtml(parent)}">../ (Parent Directory)</a></li>`;
  }

  for (const file of files) {
    let stats;
    try {
      const filePath = await resolveWithinRoot(root, path.join(dirPath, file));
      stats = await fs.stat(filePath);
    } catch (err) {
      // Ignore escaping or dangling links, including links that disappear
      // while the listing is being generated.
      if (['FORBIDDEN', 'ENOENT', 'ENOTDIR', 'ELOOP'].includes(err.code)) continue;
      throw err;
    }
    if (!stats.isFile() && !stats.isDirectory()) continue;
    const suffix = stats.isDirectory() ? '/' : '';
    const link = baseUrl + encodeURIComponent(file) + suffix;
    html += `<li><a href="${escapeHtml(link)}">${escapeHtml(file)}${suffix}</a></li>`;
  }

  html += `
      </ul>
    </body>
    </html>
  `;
  return html;
}

const server = http.createServer(async (req, res) => {
  try {
    // Set COOP and COEP headers
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'credentialless');
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate, proxy-revalidate');
    res.setHeader('Pragma', 'no-cache');
    res.setHeader('Expires', '0');

    const reqPath = decodeRequestPath(req.url);
    const root = await fs.realpath(STATIC_DIR);
    const filePath = await resolveWithinRoot(root, path.resolve(root, '.' + reqPath));
    const stats = await fs.stat(filePath);

    if (stats.isDirectory()) {
      try {
        const indexPath = await resolveWithinRoot(root, path.join(filePath, 'index.html'));
        const indexStats = await fs.stat(indexPath);
        if (indexStats.isFile()) {
          const indexData = await fs.readFile(indexPath);
          res.writeHead(200, { 'Content-Type': 'text/html' });
          res.end(indexData);
          return;
        }
        if (!indexStats.isDirectory()) throw requestError('FORBIDDEN');
      } catch (err) {
        // A missing index permits a listing, but an escaping or unreadable
        // index must not bypass the same containment checks as direct files.
        if (!['ENOENT', 'ENOTDIR'].includes(err.code)) throw err;
      }
      const dirListing = await generateDirListing(root, filePath, reqPath);
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(dirListing);
    } else if (stats.isFile()) {
      const ext = path.extname(filePath).toLowerCase();
      const contentType = mimeTypes[ext] || 'application/octet-stream';
      const data = await fs.readFile(filePath);
      res.writeHead(200, { 'Content-Type': contentType });
      res.end(data);
    } else {
      throw requestError('FORBIDDEN');
    }
  } catch (err) {
    if (err.code === 'BAD_REQUEST') {
      res.writeHead(400, { 'Content-Type': 'text/plain' });
      res.end('400 Bad Request');
    } else if (err.code === 'FORBIDDEN' || err.code === 'ELOOP') {
      res.writeHead(403, { 'Content-Type': 'text/plain' });
      res.end('403 Forbidden');
    } else if (err.code === 'ENOENT' || err.code === 'ENOTDIR') {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('404 Not Found');
    } else {
      res.writeHead(500, { 'Content-Type': 'text/plain' });
      res.end('500 Internal Server Error');
    }
  }
});

server.listen(PORT, HOST, () => {
  console.log(`Server running at http://${HOST}:${PORT}/`);
});

/** The only page a phone sees before it is paired. It names nothing about the PC and loads nothing. */
export function pairingPage(nonce: string): string {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pair this phone</title>
<style nonce="${nonce}">
  :root { color-scheme: light dark; --bg: #fff; --fg: #18181b; --soft: #63636b; --line: #d4d4d8; --bad: #b42318 }
  @media (prefers-color-scheme: dark) { :root { --bg: #18181b; --fg: #fafafa; --soft: #a1a1aa; --line: #3f3f46; --bad: #ff8a80 } }
  * { box-sizing: border-box }
  body { margin: 0; min-height: 100dvh; display: grid; place-items: center; padding: 24px; background: var(--bg); color: var(--fg); font: 17px/1.5 system-ui, sans-serif }
  main { width: 100%; max-width: 360px }
  h1 { font-size: 24px; line-height: 1.25; margin: 0 0 8px }
  p { margin: 0 0 20px; color: var(--soft) }
  label { display: block; margin-bottom: 6px }
  input { width: 100%; height: 56px; border: 1px solid var(--line); border-radius: 12px; background: transparent; color: inherit; font: 600 26px/1 ui-monospace, monospace; letter-spacing: .16em; text-align: center }
  button { width: 100%; height: 52px; margin-top: 14px; border: 0; border-radius: 12px; background: var(--fg); color: var(--bg); font: inherit; font-weight: 600 }
  button:disabled { opacity: .5 }
  :focus-visible { outline: 3px solid #3b82f6; outline-offset: 2px }
  #say { min-height: 26px; margin: 12px 0 0; color: var(--bad) }
  details { margin-top: 28px; border-top: 1px solid var(--line); padding-top: 14px; color: var(--soft); font-size: 15px }
  summary { color: var(--fg) }
  details p { margin: 10px 0 0 }
  a { color: inherit }
</style>
</head>
<body>
<main>
  <h1>Pair this phone</h1>
  <p>On your PC, open LlamaChat &gt; Settings &gt; Phone and choose Add a phone. Type the code it shows.</p>
  <form>
    <label for="code">Code</label>
    <input id="code" inputmode="numeric" autocomplete="one-time-code" maxlength="9" required autofocus>
    <button>Pair</button>
    <p id="say" role="alert"></p>
  </form>
  <details>
    <summary>Stop the browser's warning</summary>
    <p>Install <a href="/phone-access/certificate">this certificate</a> on the phone. It is valid for this PC only.</p>
    <p>Android: open the downloaded file, or go to Settings and search for "CA certificate".</p>
    <p>iPhone: open Settings &gt; Profile Downloaded and install it. Then switch it on in General &gt; About &gt; Certificate Trust Settings.</p>
  </details>
</main>
<script nonce="${nonce}">
  const form = document.querySelector('form'), code = document.querySelector('#code');
  const button = document.querySelector('button'), say = document.querySelector('#say');
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    button.disabled = true;
    say.textContent = '';
    try {
      const answer = await fetch('/phone-access/pair', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: code.value })
      });
      if (answer.ok) return location.reload();
      say.textContent = (await answer.json()).error;
      code.select();
    } catch {
      say.textContent = 'The PC did not answer. Try again.';
    }
    button.disabled = false;
  });
</script>
</body>
</html>`;
}

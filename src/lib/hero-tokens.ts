/** Hero plate: live tokenization. The tokenizer (a large vocabulary) loads only when the box gets focus. */
type Enc = typeof import('gpt-tokenizer/encoding/o200k_base');

export function initTokenPlate() {
  const root = document.querySelector<HTMLElement>('[data-token-plate]');
  if (!root) return;
  const input = root.querySelector<HTMLTextAreaElement>('[data-input]')!;
  const chips = root.querySelector<HTMLElement>('[data-chips]')!;
  const count = root.querySelector<HTMLElement>('[data-count]')!;
  let enc: Enc | null = null;
  let loading: Promise<void> | null = null;

  const show = (t: string) => t.replace(/ /g, '·').replace(/\n/g, '↵');

  function render() {
    if (!enc) return;
    const text = input.value;
    let ids: number[];
    try {
      ids = enc.encode(text);
    } catch {
      ids = enc.encode(text, { allowedSpecial: 'all' }); // text that looks like a special token
    }
    const frag = document.createDocumentFragment();
    for (const id of ids) {
      const tk = document.createElement('span');
      tk.className = 'tk';
      const b = document.createElement('b');
      b.textContent = show(enc.decode([id]));
      const i = document.createElement('i');
      i.textContent = String(id);
      tk.append(b, i);
      frag.append(tk);
    }
    chips.replaceChildren(frag);
    count.textContent = `${ids.length} ${ids.length === 1 ? 'token' : 'tokens'}`;
  }

  function load() {
    loading ??= import('gpt-tokenizer/encoding/o200k_base').then((m) => {
      enc = m;
    });
    return loading;
  }

  input.addEventListener('focus', () => {
    if (!enc) count.textContent = 'loading tokenizer…';
    load().then(render).catch(() => { count.textContent = 'tokenizer unavailable'; });
  }, { once: true });
  input.addEventListener('input', render);
}

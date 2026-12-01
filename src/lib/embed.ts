/** In-page previews: sandboxed iframes for sites that allow framing, and click-to-load YouTube. */

export function initEmbeds(root: ParentNode = document) {
  // Whole-site preview. The iframe is created only after a click, so nothing loads by default.
  root.querySelectorAll<HTMLButtonElement>('[data-preview-url]').forEach((btn) => {
    const target = root.querySelector<HTMLElement>(btn.dataset.previewTarget ?? '');
    if (!target) return;
    btn.addEventListener('click', () => {
      const open = target.hidden;
      target.hidden = !open;
      btn.setAttribute('aria-expanded', String(open));
      btn.textContent = open ? 'Hide preview' : 'Preview here';
      const frameHost = target.querySelector<HTMLElement>('[data-frame-host]');
      if (open && frameHost && !frameHost.querySelector('iframe')) {
        const f = document.createElement('iframe');
        f.src = btn.dataset.previewUrl ?? '';
        f.title = `Preview of ${btn.dataset.previewTitle ?? 'the original site'}`;
        f.loading = 'lazy';
        f.referrerPolicy = 'no-referrer';
        f.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-popups allow-forms');
        f.setAttribute('allow', 'fullscreen');
        frameHost.append(f);
      }
    });
  });

  // YouTube facade: no request to YouTube until the user presses play.
  root.querySelectorAll<HTMLButtonElement>('[data-yt]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.yt;
      if (!id) return;
      const f = document.createElement('iframe');
      f.src = `https://www.youtube-nocookie.com/embed/${id}?autoplay=1&rel=0`;
      f.title = btn.dataset.title ?? 'Video';
      f.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
      f.setAttribute('allowfullscreen', '');
      f.referrerPolicy = 'strict-origin-when-cross-origin';
      btn.replaceWith(f);
      f.focus();
    });
  });
}

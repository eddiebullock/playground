// The slot machine's symbols, drawn once and reused on the reels and in the
// pay table.

const ART = {
  seven: `<path d="M17 16h66v17C64 51 56 67 54 88H31c2-21 12-37 27-50H33v9H17z" fill="#c8102e" stroke="#6d0517" stroke-width="3" stroke-linejoin="round"/>
    <path d="M23 22h54" stroke="#ff8a98" stroke-width="4" stroke-linecap="round"/>`,
  diamond: `<path d="M29 20h42l20 24-41 43L9 44z" fill="#2f9be0" stroke="#0f4f80" stroke-width="3" stroke-linejoin="round"/>
    <path d="M29 20l-4 24 25 43 25-43-4-24-21 24z" fill="#8fd3fa"/><path d="M29 20h42L50 44z" fill="#d9f2ff"/>
    <path d="M9 44h82" stroke="#0f4f80" stroke-width="2.5"/>`,
  bell: `<circle cx="50" cy="84" r="8" fill="#8a5a12"/><path d="M50 10c5 0 8 3 8 8 15 4 22 16 22 31 0 14 3 20 9 26v4H11v-4c6-6 9-12 9-26 0-15 7-27 22-31 0-5 3-8 8-8z" fill="#f0b323" stroke="#8a5a12" stroke-width="3" stroke-linejoin="round"/>
    <path d="M33 50c0-11 4-18 11-21" stroke="#ffe9a6" stroke-width="6" stroke-linecap="round" fill="none"/><path d="M14 68h72" stroke="#8a5a12" stroke-width="3"/>`,
  bar: `<rect x="5" y="30" width="90" height="40" rx="7" fill="#17181b" stroke="#d9b45a" stroke-width="4"/>
    <text x="50" y="60" text-anchor="middle" font-family="Avenir Next, Helvetica Neue, Arial, sans-serif" font-weight="900" font-size="29" letter-spacing="2" fill="#f6e3a1">BAR</text>`,
  lemon: `<path d="M12 60c-5 2-6-5-1-8 3-21 22-36 43-34 13 1 22 7 27 15 6 0 10 5 6 9 3 22-15 42-39 43-16 1-30-9-36-25z" fill="#ffd93b" stroke="#b08900" stroke-width="3" stroke-linejoin="round"/>
    <path d="M27 48c4-9 12-15 22-16" stroke="#fff6c2" stroke-width="6" stroke-linecap="round" fill="none"/><path d="M66 20c2-9 11-13 21-11-1 9-10 14-21 11z" fill="#3f9b45" stroke="#1f5c26" stroke-width="2.5"/>`,
  cherry: `<path d="M32 58C36 38 46 24 64 15M68 64c2-20 0-36-4-49" stroke="#4d7a2a" stroke-width="5" stroke-linecap="round" fill="none"/>
    <path d="M64 15c8-8 20-8 28 0-8 8-20 8-28 0z" fill="#3f9b45" stroke="#1f5c26" stroke-width="2.5"/>
    <circle cx="30" cy="71" r="19" fill="#d7263d" stroke="#7a0c1c" stroke-width="3"/><circle cx="69" cy="75" r="19" fill="#d7263d" stroke="#7a0c1c" stroke-width="3"/>
    <path d="M20 66c1-4 4-7 8-8M59 70c1-4 4-7 8-8" stroke="#ffb3bd" stroke-width="4.5" stroke-linecap="round" fill="none"/>`,
};

const sprite = document.createElement('div');
sprite.hidden = true;
sprite.innerHTML = `<svg>${Object.entries(ART).map(([id, art]) => `<symbol id="sym-${id}" viewBox="0 0 100 100">${art}</symbol>`).join('')}</svg>`;
document.body.append(sprite);

export const symbol = (id) => `<svg class="sym" viewBox="0 0 100 100" aria-hidden="true"><use href="#sym-${id}"/></svg>`;

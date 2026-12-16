// The join codes page: fills in the addresses and prints.

import { $, $$, setText } from './ui.js';

const short = (url) => url.replace(/^https?:\/\//, '');

const res = await fetch('/api/state');
const { joinUrls, leaderboardUrl } = await res.json();
for (const el of $$('[data-url]')) setText(el, short(joinUrls[el.dataset.url]));
setText($('#leaderboard'), short(leaderboardUrl));

$('#print').addEventListener('click', () => print());

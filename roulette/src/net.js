// Find the address phones on the same Wi-Fi should use to reach this laptop.

import os from 'node:os';

const VIRTUAL = /^(utun|tun|tap|vmnet|vboxnet|docker|br-|bridge|veth|awdl|llw|ham|zt|tailscale|anpi|ap\d)/i;

function score(name, ip) {
  let s = 0;
  if (/^(en|eth|wlan|wl|wifi|wi-fi|ethernet)/i.test(name)) s += 10;
  if (VIRTUAL.test(name)) s -= 20;
  if (ip.startsWith('192.168.')) s += 5;
  else if (ip.startsWith('10.')) s += 4;
  else if (/^172\.(1[6-9]|2\d|3[01])\./.test(ip)) s += 3;
  return s;
}

/** IPv4 LAN addresses, best guess first. */
export function lanAddresses() {
  const out = [];
  for (const [name, addrs] of Object.entries(os.networkInterfaces())) {
    for (const a of addrs || []) {
      const v4 = a.family === 'IPv4' || a.family === 4;
      if (!v4 || a.internal || a.address.startsWith('169.254.')) continue;
      out.push({ name, address: a.address, score: score(name, a.address) });
    }
  }
  return out.sort((a, b) => b.score - a.score);
}

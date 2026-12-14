# Party Roulette

Roulette for a party. The wheel spins on the TV and everyone bets from their own
phone. The croupier is Joe: anyone can switch on croupier mode to run the table,
and switch it off again to hand back to the auto dealer. Joe also has a secret
panel.

It runs on your own laptop. There is nothing to install apart from Node.js: no
packages, no accounts, and no internet connection.

## What you need

- A laptop with [Node.js](https://nodejs.org) 18 or newer, plugged into the TV
  (HDMI or screen mirroring).
- The laptop and everyone's phones on the same Wi-Fi.

## Start the table

```sh
cd roulette
npm start
```

The terminal shows two addresses:

- **TV**: open `http://localhost:8080` in a browser on the laptop. Press `F` for
  full screen, then click once to turn the sound on.
- **Phones**: point the camera at the QR code on the TV, or type the address
  shown under it.

The first time, macOS asks whether `node` may accept incoming connections.
Click **Allow**, or the phones cannot reach the laptop.

## Playing

1. **Hop on.** Scan the code, pick a name and a colour, tap **Hop on**. Your
   colour marks your chips on the TV. Never played? Tap **Rules**, on the join
   screen or next to the board, for the quick version.
2. **Buy chips.** Tap **Buy chips** and pick a pack (100, 250, 500 or 1,000) or
   type an amount.
   - If there is a croupier, pay them however you agreed (cash, a bank
     transfer, IOUs). They tap **Paid: give chips** and the chips land on your
     phone.
   - With no croupier, the chips are added at once and you settle up with Joe
     at the end of the night.
3. **Bet.** Choose a chip at the bottom of the screen and tap the board: a
   number for a straight bet, the line between two numbers for a split, the
   point where four numbers meet for a corner, the outside edge of a row of three
   for a street, and so on. Tap the outside boxes (red, black, odd, even, the
   dozens and the "2 to 1" columns) for the outside bets. **Undo**, **Clear**,
   **Repeat** (last round's bets) and **Double** are under the chips. **Rules**
   explains the game in four steps. Menu, then **How to play**, lists every bet
   and what it pays.
4. **Watch the TV.** It shows everyone's chips in their colours, the countdown,
   the ball, the winning number, who won, and the last numbers.
5. **Leave whenever you like.** Menu, then **Cash out and leave**. Bets still on
   the table come back to you first. With a croupier, they check your chips and
   pay you out. To come back later, join with the same name and tap
   **Yes, that's me**.

## Croupier mode

Croupier mode is a switch in every phone's menu.

- **Switch it on** and you are the croupier. You get a **Croupier** tab next to
  the table. Whoever switches it on next takes over, unless the table has a PIN.
- **Switch it off** and the auto dealer runs the table: the wheel spins 25
  seconds after the first bet of a round, bets close 3 seconds after the ball
  is launched, and the next round opens 10 seconds after the result.

The Croupier tab has:

- **Spin the wheel** and **Next round**, and a button to return every bet.
- **Requests**: approve or decline buy-ins and cash-outs. Your own chips need no
  approval: you are the bank.
- **Players**: tap anyone to sell them chips, bet for them, correct their chips,
  hand the table over to them, or cash them out.
- **Add a player without a phone**: they sit at the table and you bet for them.
- **Bank and settle up**: what everyone bought, cashed out and still holds, and
  how the house stands.
- **Settings**: table name, the croupier's name (Joe, shown on the TV and in
  the rules), European (single zero) or American (double zero) wheel, timings, buy-in packs, free starting chips, a table limit, money per
  chip, whether the croupier approves buy-ins (turn this off for play money),
  and the TV's voice and sounds.
- **PIN**: set one so nobody else can take over. You can also start the table
  with `npm start -- --pin 1234`.
- **New night**: clears the table and keeps a copy of the old one.

## Joe's secret panel

Joe gets a secret panel, opened with a password:

1. On a phone at the table, open the menu and tap the word **Menu** five times
   quickly.
2. Type the password. The terminal prints it when the table starts
   (`Secret panel password: 4821`). It is made up the first time and saved.
   Pick your own with `npm start -- --secret YOUR-PASSWORD`, or change it in the
   panel.

The panel can:

- **Rig the next spin**: land it on a number, make one player win or lose, or
  make the house win. A rig works once. Win, lose and house rigs wait for a
  spin with bets on it.
- **Pop up on screens**: a message on everyone's phone and the TV, just the
  TV, or one person's phone. Pick **Message**, **Alarm** or **Party**. Android
  phones buzz too, and the TV reads the message out when its voice is on.
  Tick **Leave my name off it** to send it without "From Joe".
- **Slip someone chips**: they get a pop-up, and the bank counts it as a
  croupier correction.
- **Change the password**, and **Lock the panel** before anyone else gets hold
  of the phone. Otherwise the phone remembers the password until its browser
  tab is closed.

Rigged spins look normal on the TV and the phones. When someone cashes out,
their phone, and the screen of whoever pays them, says how many of the spins
they bet on were rigged and what those spins did to them. Starting a new night
tells anyone still at the table the same. That way nobody settles up real money
without knowing.

## Nothing gets lost

The table is saved to `roulette/data/table.json` as it changes. If the laptop
sleeps or the server restarts, everyone keeps their chips and the phones
reconnect on their own. The TV page also asks the laptop to keep the screen
awake while it is open.

Start a new night with **New night** in the Croupier tab, or with
`npm run fresh`. Old nights are kept in `roulette/data/nights/`.

## Options

```sh
npm start -- --port 9000                    # another port
npm start -- --pin 1234                     # croupier PIN
npm start -- --secret YOUR-PASSWORD         # password for Joe's secret panel
npm start -- --url http://192.168.1.20:8080 # the address the QR code should show
npm start -- --data /some/folder            # save the table somewhere else
npm run fresh                               # archive the saved table, start a new night
npm run demo                                # four practice players bet every round
```

`npm run demo` keeps its table in `roulette/data/demo`, apart from the real one.

## If something goes wrong

- **Phones cannot connect.** Check they are on the same Wi-Fi as the laptop.
  Guest networks often stop devices from seeing each other: use the main
  network, or a phone hotspot that the laptop joins too. Check the macOS
  firewall (System Settings, Network, Firewall). If the laptop is on more than
  one network, the terminal lists its other addresses: restart with `--url`
  and the one the phones can reach.
- **No sound on the TV.** Click the page once; browsers keep sound off until
  you do. `S` turns the sound on and off.
- **Someone's phone forgot them** (new browser, cleared data): join with the
  same name and tap **Yes, that's me**.
- **Wrong chips.** The croupier can correct anyone's chips from the Players
  list. Corrections show separately in the bank.

## Fair play

The server picks every number with Node's cryptographic random generator,
unless Joe's secret panel rigs a spin (see above). The TV and phones only
animate the ball to the number the server picked. Payouts
follow standard roulette: 35 to 1 for a straight bet down to even money for
red, black, odd, even, 1-18 and 19-36.

## For developers

```sh
npm test
```

- `server.js`: the web server, live updates (Server-Sent Events) and actions.
- `src/table.js`: the game: players, chips, bets, the croupier and the round
  clock.
- `shared/rules.js`: wheels, every bet on the table and its payout, and tap
  hit-testing. Used by the server and the browser.
- `src/qr.js`: the QR code encoder for the join link.
- `public/`: the TV page and the phone page.

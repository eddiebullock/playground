# Party Roulette

Roulette, blackjack and slots for a party, all played with one stack of chips.

- **Roulette**: the wheel spins on the TV and everyone bets from their own phone.
- **Blackjack**: the cards are real and dealt at a real table. Phones hold the
  bets, and the dealer pays out from theirs.
- **Slots**: a machine on everyone's phone.
- **Leaderboard**: everyone's winnings across all three, on any spare screen.

The croupier is Joe: anyone can switch on croupier mode to run the roulette
table, and switch it off again to hand back to the auto dealer. Joe also has a
secret panel.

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

The terminal shows these addresses:

- **TV**: open `http://localhost:8080` in a browser on the laptop. Press `F` for
  full screen, then click once to turn the sound on.
- **QR codes**: open `http://localhost:8080/codes`. There is one for each game.
  Press **Print** to get one to a page, and stand each at its table. The codes
  hold the laptop's address on your Wi-Fi, so print them on the night, at the
  venue. The roulette code is on the TV too.
- **Leaderboard**: open the address ending in `/leaderboard` on any other
  screen: a second TV, a tablet or a laptop. `F` is full screen here too. It
  also shows the three QR codes.

People join once. Scanning another game's code on the same phone opens that game
with the same name and chips, and the **Roulette**, **Blackjack** and **Slots**
links at the top of the phone page do the same.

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

## Blackjack

**Players** scan the blackjack code and tap their chips to bet. **Same again**
repeats the last bet. Once the cards are out, **Double** and **Split** put the
extra chips down (tell the dealer too). Winnings land on the phone when the
dealer pays out.

**The dealer** opens the menu on the blackjack page and switches on **Dealer
mode**. The button at the bottom of their screen is always the next step:

1. **Deal** closes the bets. Deal the cards.
2. Tap how each hand finished: **Lose**, **Push**, **Win** or **Blackjack**.
   Mark someone as soon as they go over 21. At the end, **Dealer bust** or
   **Dealer wins** marks everyone who is left.
3. **Pay out** pays everyone and opens the next bets.

For slips: **Open the bets again** if you dealt too early, **Misdeal** to return
every bet, and **Fix the last payout** to take a payout back and change it, until
the next deal. Tap a hand's name to double or split for someone without a phone,
or to undo one.

The dealer is the bank, so they do not bet. They can sell chips, approve buy-ins
and cash-outs, and add players without a phone, just like the croupier, and need
the same PIN if there is one. Blackjack pays 3 to 2, rounded down to a whole
chip; after a split, an ace and a 10 pays 1 to 1. There is no insurance and no
surrender.

## Slots

Pick a chip, then **Spin**. Only the middle line counts:

| Line | Pays (times your bet) |
| --- | --- |
| Three sevens | 200 |
| Three diamonds | 60 |
| Three bells | 40 |
| Three bars | 15 |
| Three lemons | 10 |
| Three cherries | 5 |
| Two cherries, anywhere on the line | 2 |

The machine pays back 95.7% over time, and 22% of spins pay something. The most
you can bet on a spin is 100 chips; the croupier can change that in Settings.

## The leaderboard

Winnings are what someone has won minus what they have lost tonight, in
roulette, blackjack and slots together. Chips they buy, are given or have
corrected do not count, and a bet counts once it is settled. (Roulette spins
rigged from Joe's secret panel do count.)

People who cash out stay on the board, and carry on from the same total if they
join again with the same name. On a phone, tap your chips to see your winnings
game by game and the whole leaderboard. **New night** clears it.

## Croupier mode

Croupier mode is a switch in the menu on the roulette page.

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
  the rules), European (single zero) or American (double zero) wheel, timings,
  buy-in packs, free starting chips, a table limit (for a roulette spot or a
  blackjack hand), a slots limit, money per chip, whether the croupier approves
  buy-ins (turn this off for play money), and the TV's voice and sounds.
- **PIN**: set one so nobody else can take over, here or as blackjack dealer.
  You can also start the table with `npm start -- --pin 1234`.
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
npm start -- --pin 1234                     # PIN for the croupier and the
blackjack dealer
npm start -- --secret YOUR-PASSWORD         # password for Joe's secret panel
npm start -- --url http://192.168.1.20:8080 # the address the QR codes should use
npm start -- --data /some/folder            # save the table somewhere else
npm run fresh                               # archive the saved table, start a
new night
npm run demo                                # four practice players bet on every
game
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

The server picks every roulette number and slot stop with Node's cryptographic
random generator, unless Joe's secret panel rigs a roulette spin (see above). The
panel cannot touch the slots or blackjack. The TV and phones only animate to what
the server picked, and the symbols around the line on the slots are the real
neighbours on the reel. Roulette payouts
follow standard roulette: 35 to 1 for a straight bet down to even money for
red, black, odd, even, 1-18 and 19-36.

## For developers

```sh
npm test
```

- `server.js`: the web server, live updates (Server-Sent Events) and actions.
- `src/table.js`: players, chips, winnings, the croupier, and the roulette table
  with its round clock.
- `src/blackjack.js` and `src/slots.js`: the other two games, on the same players
  and chips.
- `shared/rules.js`: wheels, every bet on the table and its payout, and tap
  hit-testing. Used by the server and the browser.
- `shared/blackjack.js` and `shared/slots.js`: what they pay, and the reels.
- `src/qr.js`: the QR code encoder for the join links.
- `public/`: the TV page, the phone page for all three games, the leaderboard and
  the QR codes page.

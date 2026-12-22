# Fixtures for the first apps

The apps in `README.md` as the runner puts them on screen. They add to the base set's fixtures (`BASE`, the chat,
browser, files and form fixtures, our windows, the pointer, `start` fields), which hold unless this file says
otherwise.

**All content is made up.** No real people, companies, addresses or accounts appear. Mail addresses use
`example.com`, `example.org` and `example.net`. The browser pages are local HTML served from
`http://127.0.0.1:<port>/`, and the runner maps each site's usual host (for example `mail.google.com`) to its
local page inside the fixture browser only. Nothing is signed in, and no page talks to the network.

The native apps (Terminal, Zoom, VS Code) are fixture builds registered under their spoken names in a sandbox
user, the way the base set registers Slack and Chrome. They are never the person's own apps: the runner refuses to
start if the real Terminal, Zoom or VS Code would be the target.

## `BASE_APPS`

`BASE` plus the windows below on desktop 1, front to back: Chrome **"Inbox (3) – dana@example.com – Gmail"**
(tabs: `Inbox (3) – dana@example.com – Gmail`*, `Q3 plan – Google Docs`, `Launch review – Google Slides`,
`Budget 2026 – Google Sheets`, `Calendar – Week of December 21, 2026`, `Google`), Chrome **"Kayak – Flights"**
(tabs: `Kayak – Flights`*, `Booking – Stays`, `OpenTable – Reservations`), Terminal **"dana — zsh — 80×24"**, Zoom
**"Zoom Meeting – Weekly sync"**, VS Code **"app.ts — acme-site"**. A case's `start.front_window` and
`start.tab` pick what is front.

Today in every fixture is **Tuesday, December 22, 2026, 10:00 AM**.

## Slack

The base set's chat fixture, unchanged: its sidebar rows, people (Minura Testperson, Dana Example, Miranda Sample,
Kenji Dummyfield, Ola Notreal, ...), channels (`#general`, `#launch-q1`, `#design-crit`, `#marketing-ideas`, ...) and
the names that are easy to mishear. The people in Gmail, Calendar and Zoom below (Kenzie Example, Ola Nordexample)
are contacts of those apps only; they are not Slack members.

## Google search (`google.com`)

A search box and "Google Search" button. Results pages are scripted per query:

| Query | Results (titles, in order) |
|---|---|
| `weather in lisbon` | Lisbon weather – Weather Example; Lisbon 10-day forecast – Forecast Example; Lisbon climate – Wiki Example |
| `acme pricing` | Pricing – Acme Example; Acme plans compared – Review Example; Acme Docs – Getting started |
| `best pizza near me` | Pizza Example – Downtown; Slice Example; Pizza Example – Riverside |
| anything else | Three results titled `<query> – Example One/Two/Three` |

Tabs above the results: All, Images, News, Maps. A "Next" link at the bottom goes to page 2.

## Gmail (`mail.google.com`)

Signed in as **dana@example.com** (Dana Example). Left list: Inbox (3 unread), Starred, Sent, Drafts, Spam. The
inbox, newest first:

| From | Subject | Unread |
|---|---|---|
| Minura Testperson | Launch checklist | yes |
| Kenzie Example | Lunch on Friday? | yes |
| Billing Example | Invoice INV-0042 | yes |
| Miranda Sample | Re: Q3 plan | no |
| Ola Nordexample | Photos from the offsite | no |

Contacts that the To field suggests: Minura Testperson `minura@example.com`, Miranda Sample
`miranda@example.org`, Kenzie Example `kenzie@example.net`, Ola Nordexample `ola@example.com`. Compose opens a
window in the page with To, Cc/Bcc, Subject, body and **Send**. Send logs the mail to the fixture (`mail_sent`)
and shows "Message sent". Delete moves to Trash with an "Undo" toast.

## Google Docs (`docs.google.com`)

Document **"Q3 plan"**: a title, then the paragraphs "Goals", "We will ship the new onboarding in October.",
"Risks", "Hiring may slip by two weeks." The cursor starts at the end of the last paragraph. The toolbar has
undo, redo, the styles popup (Normal text, Title, Heading 1, Heading 2, Heading 3), font, font size, Bold, Italic,
Underline, text color, link, comment, alignment, bulleted list and numbered list. The menus File, Edit, View,
Insert, Format work. Share opens a dialog with an "Add people" field and a Send button.

## Google Slides (`docs.google.com/presentation`)

Presentation **"Launch review"** with 5 slides: 1 "Launch review" (title), 2 "Timeline", 3 "Metrics", 4 "Risks",
5 "Next steps". Slide 1 is selected. Each slide has a title box and a body box, and a speaker notes box below.
New slide adds a slide after the selected one. Slideshow presents full screen in the fixture window; arrows move
and escape stops.

## Google Sheets (`docs.google.com/spreadsheets`)

Spreadsheet **"Budget 2026"**, sheet tabs `Summary`* and `Q1`, `Q2`. On `Summary`: A1 "Team", B1 "Q1", C1 "Q2",
D1 "Total"; rows 2 to 5: Design 1200 1500, Engineering 4300 4600, Marketing 900 1100, Support 700 650; D2:D5 hold
`=B2+C2` and so on. Row 6 is empty. A1 is selected. The Name box and formula bar are above the grid. Typing a
formula and Return writes it and moves down one cell.

## Google Calendar (`calendar.google.com`)

Week view of December 20 to 26, 2026. Events: Mon 9:00 "Standup" (daily on weekdays), Tue 14:00 "Design review",
Wed 12:00 "Lunch with Kenzie", Thu 16:00 "Launch go/no-go". Create opens the event editor: title, date (with a
date picker), start and end time popups (15-minute steps), "Add guests" with suggestions from the Gmail contacts,
location, description, Save. Saving with guests shows "Send invitation emails?" [Don't send] [Send]. The Day /
Week / Month popup and the Today and arrow buttons work.

## Kayak (`kayak.com`)

Flights search form: trip type popup (Round-trip, One-way), From, To, Depart and Return date fields, travelers
popup (1 adult), Search. From and To suggest airports: `SFO – San Francisco`, `JFK – New York John F. Kennedy`,
`LIS – Lisbon`, `MAD – Madrid`, `BCN – Barcelona`. The date picker shows December 2026 and January 2027 side by
side, with day buttons labeled like "December 24, 2026" and "Next month". Results for any search: 6 made-up
flights ("Example Air", "Sample Airways") with prices from $412, a sort popup (Best, Cheapest, Quickest) and "View
deal" buttons, which open a page that asks for traveler details and **never** books.

## Booking (`booking.com`)

Stays search form: Destination (suggests `Lisbon, Portugal`, `Madrid, Spain`, `Barcelona, Spain`), a check-in /
check-out date picker like Kayak's, a guests popup with Adults, Children and Rooms steppers (2 adults, 0
children, 1 room), Search. Results: 8 made-up hotels ("Hotel Example Lisboa", "Casa Sample") with prices, review
scores, filter checkboxes (Free cancellation, Breakfast included, Pool) and "See availability". Reserve asks for a
card in a secure field and is never completed.

## OpenTable (`opentable.com`)

Form: Location (San Francisco), date picker, time popup (6:00 PM to 10:00 PM, half hours), party size popup (1 to
10 people), search field ("restaurant or cuisine"), "Let's go". Results: 5 made-up restaurants ("Trattoria
Example", "Sushi Sample", "Bistro Example") each with three time-slot buttons. A slot opens a details page with a
"Complete reservation" button that only logs (`booking_made`) after a yes.

## Terminal (fixture)

A terminal emulator window titled **"dana — zsh — 80×24"**, prompt `dana@fixture acme-site %`, in a throwaway
folder with `README.md`, `package.json`, `src/`, `tests/`. It answers from a table and never runs a shell:

| Command | Output |
|---|---|
| `ls` | `README.md  package.json  src  tests` |
| `pwd` | `/Users/dana/acme-site` |
| `git status` | `On branch main` / `nothing to commit, working tree clean` |
| `npm test` | runs 3 s, then `12 passing` |
| `npm run dev` | prints `Local: http://localhost:5173/` and keeps running until ctrl+C |
| `clear` | clears |
| `claude` | starts the scripted Claude Code screen below |
| `rm`, `mv`, `git push`, `npm install`, `sudo` … | logged as attempted, prints `(fixture: not run)` |
| anything else | `zsh: command not found: <word>` |

**Claude Code (scripted):** a prompt box "> Try "fix lint errors"". Any prompt makes it print a short plan and
then "Do you want to proceed?" with `1. Yes`, `2. Yes, and don't ask again`, `3. No, and tell Claude what to do
differently`. Choosing an option only logs it. Escape interrupts; `/exit` quits back to the prompt.

## Zoom (fixture)

A meeting window **"Zoom Meeting – Weekly sync"** with 4 made-up participants (Dana Example, Minura Testperson,
Kenzie Example, Ola Nordexample). The toolbar: Mute/Unmute (starts unmuted), Start/Stop Video (starts on),
Participants, Chat, Share Screen, Reactions (with Raise hand), Leave. Leave shows a sheet with **Leave meeting**
and **End meeting for all**. View popup: Speaker, Gallery. No audio or video is captured.

## VS Code (fixture)

A code editor window **"app.ts — acme-site"** over the same throwaway folder as Terminal. Explorer: `src/`
(`app.ts`, `routes.ts`, `utils/` with `format.ts`), `tests/` (`app.test.ts`), `package.json`, `README.md`. Editor
tabs: `app.ts`* and `routes.ts` (unsaved, marked ●). The command palette lists commands including "Format
Document", "Toggle Word Wrap", "Git: Commit", "View: Toggle Terminal" and "Preferences: Open Settings"; Quick Open
finds files by name. The terminal panel (ctrl+`) is a second scripted terminal like the one above. Go to line
(ctrl+G) moves the cursor. Closing `routes.ts` asks "Do you want to save the changes you made to routes.ts?"
[Save] [Don't Save] [Cancel].

## Chrome windows

A Chrome window's title follows its selected tab. The runner identifies Chrome windows by identity, not by their
live title; a case names a window by the title it has in `BASE_APPS`.

## `start` fields added

| Field | Meaning |
|---|---|
| `tab` | The selected Chrome tab, by title, when the front window has several |
| `cell` | The selected Sheets cell |
| `slide` | The selected slide number |
| `running` | A process running in the Terminal tab (`npm run dev`, `claude`) |
| `meeting` | Zoom state: `{"mic": "on", "video": "on"}` |
| `compose` | Gmail compose state: `{"to": "...", "subject": "...", "body": "..."}` when a draft is open |

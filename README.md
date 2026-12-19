# One road, one day

My portfolio, built as a 3D anime road. A scooter rides through my résumé: morning in Nepal, noon in Texas, sunset in New York and night in Japan.

**[Ride it](https://maybesayon.github.io)** or **[read it as a page](https://maybesayon.github.io/classic.html)**.

[![Title card: a scooter rider in a red scarf passes a white stupa under prayer flags, with snow mountains behind](world/assets/share.jpg)](https://maybesayon.github.io)

I study computer science at the University of North Texas and I am looking for a Summer 2027 software engineering internship in AI/ML and backend systems. You can reach me on [LinkedIn](https://linkedin.com/in/upasay) or at the last stop of the road.

## The road

It is about 1.7 km long and has ten stops, in this order:

| Stop | Where it stands |
|---|---|
| Home | A temple square in Lalitpur, Nepal |
| Work experience | Three offices in a brick lane |
| Education | The University of North Texas, in a field of bluebonnets |
| The goal | New York at sunset, just after the rain |
| Research | A library in a lantern town in Japan |
| Tollbooth | A toll gate across the street that counts requests |
| Blackout | A street that loses its power and gets it back |
| More projects | Market stalls |
| Tech stack | A garage in the neon city |
| Contact | The harbour at midnight |

| | |
|---|---|
| ![A pagoda temple on a brick square](world/assets/page/home.webp) | ![The university building behind a lawn and oak trees](world/assets/page/education.webp) |
| ![A New York avenue with yellow cabs and the sun at its end](world/assets/page/goal.webp) | ![A library open to a lantern-lit street](world/assets/page/research.webp) |
| ![A garage with a neon sign that says Tech stack](world/assets/page/stack.webp) | ![A harbour at night with a giant screen and a red gate in the water](world/assets/page/contact.webp) |

The scooter rides by itself and pulls over at every stop. You can take over at any time:

| Key | What it does |
|---|---|
| W A S D or the arrow keys | Ride and steer |
| Shift | Go faster |
| Space | Hop |
| E | Open the stop next to you |
| 1 to 9, then 0 | Jump to a stop |
| H | Horn |
| M | Sound on or off |
| R | Back onto the road |

On a phone, drag a finger.

## How it works

Plain JavaScript modules, three.js and WebGL shaders. There is no framework and no build step.

- **The day follows the road.** Bends, hills, sky and light are all read from one number, the metres along the road. Riding on turns morning into night. See [route.js](world/js/next/route.js) and [skykeys.js](world/js/next/skykeys.js).
- **The anime look is drawn by shaders.** Surface colour is multiplied by light, shade turns violet, brush grain roughens the edge between the two, and a last pass adds thin ink lines. See [engine.js](world/js/next/engine.js).
- **A whole street costs a handful of draw calls.** Houses, signs and plants of an area are written into a few big, compact buffers. See [kit.js](world/js/next/kit.js).
- **Only what you can see is drawn.** Each place knows from which stretch of road it can be seen. A slow machine first loses far things, then reflections, and only then sharpness. See [zones.js](world/js/next/zones.js) and [main.js](world/js/next/main.js).
- **The textures are painted by code.** Python scripts paint the walls, roofs, clouds, mountains and flowers stroke by stroke, and sculpt the rider and the scooter from smooth shapes. See [art](art).
- **The sound is made in the browser.** There are no recordings. One slow tune changes its instruments with the time of day. See [sound.js](world/js/next/sound.js).
- **Nobody is locked out.** The [page version](https://maybesayon.github.io/classic.html) has the same content without 3D, and the ride offers it when a device cannot run the world.

## Folders

| Folder | What is in it |
|---|---|
| [world](world) | The website, exactly as it is online |
| [world/js/content.js](world/js/content.js) | The résumé text |
| [world/js/next](world/js/next) | The ride: engine, road, scooter, stops |
| [world/js/next/zones](world/js/next/zones) | Nepal, the road above the clouds, Texas, the bridge, New York and the sea road |
| [art](art) | The scripts that paint the textures and sculpt the rider |

## Run it

```bash
python3 serve.py
```

Then open http://localhost:5174

## Repaint the textures

The finished textures are in the repository, so this is only needed to change them. It takes Python with three packages, and a C compiler for the mountains.

```bash
pip install numpy scipy pillow
python3 art/rider.py      # the rider and the scooter
python3 art/sky.py        # clouds and the mountains of Japan
python3 art/skyline.py    # the city across the bay
python3 art/foliage.py    # leaves, grass and flowers
python3 art/flowers2.py   # bluebonnets, paintbrush, marigolds, rhododendron
python3 art/surfaces.py   # walls, roofs and paving for Japan
python3 art/surfaces2.py  # the same for Nepal, Texas and New York
python3 art/ranges.py     # the Himalaya, Texas and the New York skyline
```

## Credits

[three.js](https://threejs.org) draws the world. The ink lines and the cool shade build on ideas from [Sakura Crossing](https://github.com/Kenton-GMI/sakura-crossing) by Kenton Wang. Everything else that is not mine, with its licence, is listed in [CREDITS.md](world/CREDITS.md).

# Slow Light City

A city where light moves at 6 m/s, so you can basically jog at light speed. Written in C++ and OpenGL, the whole city is one big shader. Windows only.

When you run fast, all the relativity stuff kicks in. The street bends into a tunnel, colours shift, trees go pink and buses look rotated even though they drive straight. Keys 1 to 5 turn each effect on or off (aberration, colour, brightness, light delay, length contraction).

## Build

You need the Visual Studio 2022 Build Tools, then run `build.cmd`. Put ffmpeg on your PATH if you want to render videos.

## Setup

Textures:

    python textures/make_textures.py

The real street is optional. Without it you get the procedural city. Download the Sketchfab models below as GLB into `assets/sketchfab/<model id>/model.glb` (the ids are in `assets/models.py`), then:

    python assets/bake_street.py

The bake is around 900 MB, so it's not in the repo.

## Run

    lightspeed.exe --mesh --sun 180 6

Click to look around, WASD to move, Shift to go harder, Space to stop. `[` and `]` change the speed of light, H toggles the HUD, V is split view (Newton vs relativity) and F12 takes a screenshot.

Render a still or a video:

    lightspeed.exe --mesh --sun 180 6 --shot out.png --spp 16
    lightspeed.exe --mesh --sun 180 6 --path paths\demo-run.txt --video demo.mp4

## Checks

`checks/formulas.py` tests the shader maths against the textbook formulas. `checks/render_checks.py` renders a few frames and measures pixels, e.g. a bus at 0.8c has to come out at 0.6 of its length.

## Credits

Models from Sketchfab, CC BY 4.0:

- 1994 Peugeot 405 GLX (facelift version) by Mehrdad995
- 2003 Chevrolet Express GMC Savana 2500 Cargo Van by Ddiaz Design
- 2019 Chevrolet Silverado Trail Boss Z71 by Ddiaz Design
- American fire hydrant by Fayruso
- Bench by Spark
- Building by golukumar
- Bus stop by Mentalist
- Chevrolet Caprice Station Wagon 1998 by Doz3
- City Apartment Building by fredbear1211
- City Building Downtown 03 by jimbogies
- Detailed Old NYC Building by 99.Miles
- Generic Sedan Car by MMC Works
- MAN Lion's City 12G (EfficiencyHybrid) by KarpWorkz
- Melodia City Hotel by Dreaming Dogg
- oak trees by DJMaesen
- Office building 2 by Nikitos & 3130
- Sclater Street Corner Building by artfletch
- Singapore Office Skyscraper [FREE] by 99.Miles
- Small price car by Oliv1e
- Street Lamp by bez_glaza
- Trash Can by Lyskilde

Textures from Poly Haven (CC0). Material spectra from the ECOSTRESS spectral library. RGB to spectrum uses the Jakob and Hanika 2019 sigmoid model, and the tone curve is AgX.

## License

MIT

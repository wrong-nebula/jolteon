# The pelican film: what Sculta + Jolteon needed to keep up with Blender

"A pelican riding a bicycle" started as a one-line drawing test for language models. It is now a popular short-video format: the same prompt given to a model from a year ago and to a current one, side by side. Our version of the prompt asked for a short film made in Blender.

We made that film twice with the same model, story, shot list and soundtrack: 16 shots, 92.7 s, 1920x804, 24 fps, 2224 frames. The first film was made in Blender 5.3. For the second one the pelican, bicycle, sets, animation and cameras were made again from scratch as Sculta scripts and rendered with Jolteon.

![The same three moments in Blender, in Sculta + Jolteon, and with motion blur added](motion_blur.jpg)

The modelling side held up well: the whole rider is one text file that evaluates in a fraction of a second. These are the gaps that were visible in the finished film.

| Gap | What it looked like | Status |
| --- | --- | --- |
| No motion blur | Wheels and fast passes strobe, every frame is a sharp still | [Proposed](https://github.com/wrong-nebula/jolteon/pull/40) |
| Poses of one Sculta script do not share a vertex layout | Motion blur and morph targets have nothing to interpolate | [Proposed](https://github.com/wrong-nebula/sculta/issues/918) |
| The camera stops seeing at 1 km, with no way to change it | Stars placed further away disappear | [Proposed](https://github.com/wrong-nebula/jolteon/pull/41) |
| Denoiser and depth of field | Defocused areas get dotted edges, so those shots are rendered without denoising and stay grainy | Open |
| A thin light beam next to a bright moon | Too noisy at film sample counts; Blender's volumetric headlight has no counterpart in our version | Open |
| No clouds or night sky | Clouds are solid meshes, the skies are images painted by a separate script | Open |
| No timeline, skeleton or skinning | A Python script evaluates the model again for every frame | Out of scope for Sculta core by its contribution rules |

The two films differ in art direction too, so the picture compares features, not taste.

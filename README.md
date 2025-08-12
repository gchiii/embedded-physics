# embedded-physics

A Rust library to implement simple 2D physics (bouncing objects, collision detection, and movement) on top of the [`embedded-graphics`](https://github.com/embedded-graphics/embedded-graphics) library.

## Features

- **Sprite abstraction**: Easily create and manage geometric objects (sprites) with velocity, area, and collision logic.
- **Physics simulation**: Move sprites, detect collisions, and handle bouncing within boundaries.
- **Generic geometry**: Supports lines, rectangles, circles, triangles, and polylines.
- **No-std**: Designed for embedded and resource-constrained environments.
- **Optional [`nalgebra`] support**: Use advanced math types and operations with the `nalgebra` feature.
- **Frame buffer support**: Draw sprites into a frame buffer with the `framebuffer` feature.
- **Defmt logging**: Integrated logging for debugging on embedded targets.

## Usage

Add to your `Cargo.toml`:

```toml
[dependencies]
embedded-physics = "0.1"
```

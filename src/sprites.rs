use defmt::info;
use embedded_graphics::prelude::{Angle, ContainsPoint, Dimensions, DrawTarget, PixelColor, Point, PointsIter, Transform};
use embedded_graphics::primitives::{self, PrimitiveStyle, StyledDrawable};
use embedded_graphics::primitives::{
    Line,
    Rectangle,
    Circle,
    // Ellipse,
    // Arc,
    // Sector,
    Triangle,
    Polyline,
    // RoundedRectangle
};
use embedded_graphics::Drawable;
use heapless::Vec;
use num_traits::{Float, ToPrimitive};

use crate::geometry::{Area, ClosestEdge, ClosestPoint, PointExt, SurfaceNormal};
use crate::vectors::*;

#[cfg(feature = "framebuffer")]
use embedded_graphics_framebuf::backends::FrameBufferBackend;

/// An enum that serves as a wrapper around the various Primitives from the embedded-graphics library.
/// 
/// This allows for generic handling of different shapes as a single type.
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, defmt::Format)]
pub enum SpritePrimitive<'a> 
{
    Line(Line),
    Circle(Circle),
    Rectangle(Rectangle),
    Polyline(Polyline<'a>),
    Triangle(Triangle),
}

impl<'a> ContainsPoint for SpritePrimitive<'a> {
    /// Checks if the given point is contained within the primitive.
    fn contains(&self, point: Point) -> bool {
        match self {
            SpritePrimitive::Line(line) => line.points().any(|p| p == point), 
            SpritePrimitive::Circle(circle) => circle.contains(point),
            SpritePrimitive::Rectangle(rectangle) => rectangle.contains(point),
            SpritePrimitive::Polyline(polyline) => polyline.points().any(|p| p == point),
            SpritePrimitive::Triangle(triangle) => triangle.contains(point),
        }
    }
}

impl<'a> Default for SpritePrimitive<'a> {
    /// Returns a default primitive (a circle).
    fn default() -> Self {
        SpritePrimitive::Circle(Circle::default())
    }
}

impl<'a> SpritePrimitive<'a> {
    /// Returns the center point of this primitive.
    pub fn center(&self) -> Point {
        match self {
            SpritePrimitive::Line(line) => line.bounding_box().center(),
            SpritePrimitive::Circle(circle) => circle.center(),
            SpritePrimitive::Rectangle(rectangle) => rectangle.center(),
            SpritePrimitive::Polyline(polyline) => polyline.bounding_box().center(),
            SpritePrimitive::Triangle(triangle) => {
                let sum_x: i32 = triangle.vertices.iter()
                    .map(|p| p.x)
                    .sum();
                let sum_y: i32 = triangle.vertices.iter()
                    .map(|p| p.y)
                    .sum();
                Point::new(sum_x/3, sum_y/3)
            },
        }
    }

    /// Approximate distance between the perimeters of two primitives.
    pub fn distance(&self, rhs: &Self) -> i32 {
        let p1 = self.perimeter_point_near(rhs.center());
        let p2 = rhs.perimeter_point_near(self.center());
        p1.distance(p2)
    }

    /// Returns the closest point on the perimeter to an arbitrary point.
    pub fn perimeter_point_near(&self, point: Point) -> Point {
        match self {
            SpritePrimitive::Line(line) => line.closest_point(point),
            SpritePrimitive::Circle(circle) => {
                let mut delta = point - circle.center();
                let magnitude_x_2 = delta.magnitude() * 2;
                if magnitude_x_2 != 0 {
                    delta.x = (circle.diameter as i32 * delta.x) / magnitude_x_2;
                    delta.y = (circle.diameter as i32 * delta.y) / magnitude_x_2;
                }
                circle.center() + delta
            },
            SpritePrimitive::Rectangle(rectangle) => rectangle.closest_edge(point).closest_point(point),
            SpritePrimitive::Polyline(polyline) => polyline.closest_edge(point).closest_point(point),
            SpritePrimitive::Triangle(triangle) => triangle.closest_edge(point).closest_point(point),
        }
    }
}


impl<'a, C: PixelColor> StyledDrawable<PrimitiveStyle<C>> for SpritePrimitive<'a> {
    type Color = C;

    type Output = ();

    fn draw_styled<D>(&self, style: &PrimitiveStyle<C>, target: &mut D) -> Result<Self::Output, D::Error>
    where
        D: DrawTarget<Color = Self::Color> {
        match self {
            SpritePrimitive::Line(line) => line.draw_styled(style, target),
            SpritePrimitive::Circle(circle) => circle.draw_styled(style, target),
            SpritePrimitive::Rectangle(rectangle) => rectangle.draw_styled(style, target),
            SpritePrimitive::Polyline(polyline) => polyline.draw_styled(style, target),
            SpritePrimitive::Triangle(triangle) => triangle.draw_styled(style, target),
        }
    }
}

impl<'a> Area for SpritePrimitive<'a> {
    /// Returns the area of the primitive.
    fn area(&self) -> u32 {
        match self {
            SpritePrimitive::Line(_line) => 0,
            SpritePrimitive::Rectangle(rectangle) => rectangle.size.area(),
            SpritePrimitive::Circle(circle) => {
                // Area = (π/4) × d^2, where 'd' is the diameter
                let d_squared = circle.diameter * circle.diameter;
                let area = (core::f32::consts::PI/4.0) * d_squared as f32;
                area as u32
            },
            SpritePrimitive::Polyline(polyline) => {
                // just use the bounding box for now, we can revisit later
                polyline.bounding_box().size.area()
            },
            SpritePrimitive::Triangle(triangle) => {
                let (p1, p2, p3) = triangle.vertices.into();
                ((p2.x - p1.x) * (p3.y - p1.y) - (p3.x - p1.x) * (p2.y - p1.y)).unsigned_abs() / 2
            },
        }
    }
}

impl<'a> Dimensions for SpritePrimitive<'a> {
    fn bounding_box(&self) -> primitives::Rectangle {
        match self {
            SpritePrimitive::Line(line) => line.bounding_box(),
            SpritePrimitive::Circle(circle) => circle.bounding_box(),
            SpritePrimitive::Rectangle(rectangle) => rectangle.bounding_box(),
            SpritePrimitive::Polyline(polyline) => polyline.bounding_box(),
            SpritePrimitive::Triangle(triangle) => triangle.bounding_box(),
        }
    }
}

impl<'a> From<primitives::Line> for SpritePrimitive<'a> {
    fn from(value: primitives::Line) -> Self {
        Self::Line(value)
    }
}
impl<'a> From<primitives::Circle> for SpritePrimitive<'a> {
    fn from(value: primitives::Circle) -> Self {
        Self::Circle(value)
    }
}
impl<'a> From<primitives::Rectangle> for SpritePrimitive<'a> {
    fn from(value: primitives::Rectangle) -> Self {
        Self::Rectangle(value)
    }
}
impl<'a> From<primitives::Triangle> for SpritePrimitive<'a> {
    fn from(value: primitives::Triangle) -> Self {
        Self::Triangle(value)
    }
}
impl<'a> From<primitives::Polyline<'a>> for SpritePrimitive<'a> {
    fn from(value: primitives::Polyline<'a>) -> Self {
        Self::Polyline(value)
    }
}

impl<'a> Transform for SpritePrimitive<'a> {
    fn translate(&self, by: Point) -> Self {
        match self {
            SpritePrimitive::Line(line) => line.translate(by).into(),
            SpritePrimitive::Circle(circle) => circle.translate(by).into(),
            SpritePrimitive::Rectangle(rectangle) => rectangle.translate(by).into(),
            SpritePrimitive::Polyline(polyline) => polyline.translate(by).into(),
            SpritePrimitive::Triangle(triangle) => triangle.translate(by).into(),
        }
    }

    fn translate_mut(&mut self, by: Point) -> &mut Self {
        *self = self.translate(by);
        self
    }
}

impl<'a> SurfaceNormal for SpritePrimitive<'a> {
    fn surface_normal(&self, point:Point ) -> Point {
        match self {
            SpritePrimitive::Line(line) => line.surface_normal(point),
            SpritePrimitive::Circle(circle) => circle.surface_normal(point),
            SpritePrimitive::Rectangle(rectangle) => rectangle.surface_normal(point),
            SpritePrimitive::Polyline(polyline) => polyline.surface_normal(point),
            SpritePrimitive::Triangle(triangle) => triangle.surface_normal(point),
        }
    }
}

pub type SpriteVelocity = SpriteVectorFloat;

#[derive(Copy, Clone, PartialEq, PartialOrd, Debug, defmt::Format)]
pub struct Sprite<'a, C> 
where 
    C: PixelColor,
{
    name: &'a str,
    style: PrimitiveStyle<C>,
    line_style: Option<PrimitiveStyle<C>>,
    shape: SpritePrimitive<'a>,
    area: u32,
    velocity: Option<SpriteVelocity>,
}

impl<'a, C: PixelColor, > Drawable for Sprite<'a, C> {
    type Color = C;
    type Output = ();

    /// Draws the sprite on the given target.
    fn draw<D>(&self, target: &mut D) -> Result<Self::Output, D::Error>
    where
        D: DrawTarget<Color = Self::Color> {
        self.shape.draw_styled(&self.style, target)?;
        if let Some(line_style) = self.line_style {
            if let Some(velocity) = self.velocity {
                let center: Point = self.shape.center();
                let delta: Point = velocity.into();
                Line::with_delta(center, delta).draw_styled(&line_style, target)?;
            }
        }
        Ok(())
    }
}

impl<'a, C: PixelColor, > Default for Sprite<'a, C> {
    /// Returns a default sprite (circle, default style, no velocity).
    fn default() -> Self {
        let shape = SpritePrimitive::default();
        let area = shape.area();
        Self { 
            name: Default::default(), 
            style: Default::default(), 
            line_style: Default::default(), 
            shape, 
            area, 
            velocity: Default::default(),
        }
    }
}

impl<'a, C: PixelColor, > Sprite<'a, C> {
    /// Creates a new sprite with the given name and shape.
    pub fn new(name: &'a str, shape: impl Into<SpritePrimitive<'a>>) -> Self {
        let shape: SpritePrimitive<'a> = shape.into();
        let area = shape.area();
        Self {
            name,
            shape,
            area,
            ..Default::default()
        }
    }

    /// Sets the fill style for the sprite.
    pub fn with_style(self, style: PrimitiveStyle<C>) -> Self {
        Self {
            style,
            ..self
        }
    }

    /// Sets the line style for the sprite (used for velocity vector).
    pub fn with_line_style(self, line_style: PrimitiveStyle<C>) -> Self {
        Self {
            line_style: Some(line_style),
            ..self
        }
    }

    /// Sets the velocity for the sprite.
    pub fn with_velocity(self, velocity: SpriteVelocity) -> Self {
        Self {
            velocity: Some(velocity),
            ..self
        }
    }
        
    /// Returns the shape of the sprite.
    pub fn shape(&self) -> SpritePrimitive<'a> {
        self.shape
    }
    
    /// Returns the velocity of the sprite, or zero if not set.
    pub fn velocity(&self) -> SpriteVelocity {
        match self.velocity {
            Some(v) => v,
            None => Velocity::zero(),
        }
    }
    
    /// Returns a mutable reference to the velocity.
    pub fn velocity_mut(&mut self) -> &mut Option<SpriteVelocity> {
        &mut self.velocity
    }
    
    /// Sets the velocity of the sprite.
    pub fn set_velocity(&mut self, velocity: SpriteVelocity) {
        if velocity == Velocity::zero() {
            self.velocity = None;
        } else {
            self.velocity = Some(velocity);
        }
    }
}


impl<'a, C: PixelColor, > Sprite<'a, C> {
    /// Returns the direction of the sprite's velocity as a unit vector.
    pub fn direction(&self) -> SpriteVelocity {
        match self.velocity {
            Some(v) => v.direction(),
            None => SpriteVelocity::default(),
        }
    }

    /// Returns the speed (magnitude) of the sprite's velocity.
    pub fn speed(&self) -> f32 {
        match self.velocity {
            Some(v) => v.speed(),
            None => 0.0,
        }        
    }

    /// Computes the next position of the sprite based on its velocity.
    pub fn next_position(&self) -> SpritePrimitive<'_> {
        match self.velocity {
            Some(v) => self.shape.translate(v.into()),
            None => self.shape(),
        }
    }

    /// Returns the area of the sprite.
    pub fn area(&self) -> u32 {
        self.area
    }
    
    /// Returns true if the sprite is moving.
    pub fn is_moving(&self) -> bool {
        self.velocity.is_some()
    }

    /// Returns the distance between this sprite and another.
    pub fn distance_between(&self, other: &Self) -> i32 {
        self.shape.distance(&other.shape)
    }

    /// Returns the center point of the sprite.
    #[inline]
    pub fn center(&self) -> Point {
        self.shape.center()
    }
    
    /// Rough estimate of distance between the bounding boxes of this and another sprite.
    pub fn box_distance(&self, other: &Self) -> i32 {
        let area_of_distance = self.center().distance_squared(other.center());
        let area_of_objects = self.area() + other.area();
        area_of_distance - area_of_objects as i32
    }

    /// Returns the box distance after moving both sprites.
    fn next_box_distance(&self, other: &Self) -> i32 {
        let p1 = self.next_position();
        let p2 = other.next_position();
        let area_of_distance = p1.center().distance_squared(p2.center());
        let area_of_objects = self.area() + other.area();
        area_of_distance - area_of_objects as i32
    }

    /// Returns true if the sprites are about to collide in the next step.
    pub fn about_to_collide(&self, other: &Self) -> bool {
        let current = self.box_distance(other);
        let next = self.next_box_distance(other);
        if current > next {
            // moving closer
            next < 1
        } else {
            false
        }
    }
    
    /// Returns true if the sprites are colliding.
    pub fn is_collision(&self, sprite2: &Self) -> bool {
        let distance = self.distance_between(sprite2);
        distance < 2
    }
    
    /// Sets the velocity direction from an angle.
    pub fn set_direction_from_angle(&mut self, direction: Angle) {
        let radius = self.half_width().to_f32().unwrap() + 1.0;
        let angle = direction.to_radians();
        let (mut x, mut y) = Float::sin_cos(angle);
        x *= radius;
        y *= radius;
        self.set_velocity(Point::new(x.to_i32().unwrap(), y.to_i32().unwrap()).into());
    }

    /// Returns half the width of the sprite's bounding box.
    fn half_width(&self) -> u32 {
        self.shape.bounding_box().size.width / 2
    }

    /// Moves the object by applying the direction vector, while checking against containing rectangle.
    pub fn move_object_bounded(&mut self, boundary: & impl Dimensions) {
        if let Some(mut delta) = self.velocity {
            let center = self.shape.center();
            let width = self.half_width() as i32;
    
            // check against bounds
            let r = boundary.bounding_box();
            let top_left = r.top_left;
            let bottom_right = Point::new(top_left.x + r.size.width as i32, top_left.y + r.size.height as i32);
    
            if (center.x - top_left.x) <= width || (bottom_right.x - center.x) <= width {
                // bounce off x axis
                delta.x = -delta.x;
            }
            if (center.y - top_left.y) <= width || (bottom_right.y - center.y) <= width {
                // bounce off y axis
                delta.y = -delta.y;
            }
    
            self.set_velocity(delta);
            self.shape.translate_mut(delta.into());
        }
    }

    /// Applies the velocity to the position of the shape (ignoring any collisions).
    pub fn move_object(&mut self) {
        if let Some(delta) = self.velocity {        
            self.shape.translate_mut(delta.into());
        }
    }

    /// Updates the velocity of the sprite after a collision with another sprite.
    pub fn update_velocity(&mut self, other: &Self) -> bool {        
        let vec = other.shape.surface_normal(self.shape.center());
        if vec == Point::zero() {
            panic!("surface normal for {} is zero", other.name);
        }

        let collision_normal = SpriteVelocity::from(vec);
        let v1 = self.velocity();
        let v2 = v1.calculate_reflection(&collision_normal);
        self.set_velocity(v2);
        v1 != v2
    }
}

/// A wrapper for a mutable buffer of pixel colors, used for framebuffer backends.
#[derive(Debug)]
pub struct SpriteContainerBuf<'a, C: PixelColor>(pub &'a mut [C]);


#[cfg(feature = "framebuffer")]
impl<'a, C: PixelColor> FrameBufferBackend for SpriteContainerBuf<'a, C> {
    type Color = C;


    fn set(&mut self, index: usize, color: Self::Color) {
        self.0[index] = color
    }

    fn get(&self, index: usize) -> Self::Color {
        self.0[index]
    }

    fn nr_elements(&self) -> usize {
        self.0.len()
    }
}

impl<'a, C: PixelColor> SpriteContainerBuf<'a, C> {
    /// Creates a new SpriteContainerBuf from a mutable array reference.
    pub fn new<const SIZE: usize>(buf: &'a mut [C; SIZE]) -> Self {
        Self(buf)
    }
    
    // pub const fn create_raw<const SIZE: usize>() -> [C; SIZE] {
    //     [C; SIZE]
    // }

    // pub fn create_vec(width: usize, height: usize) -> Vec<C, esp_alloc::InternalMemory> {
    //     let mut buf = Vec::<C, esp_alloc::InternalMemory>::with_capacity_in(width * height, esp_alloc::InternalMemory);
    //     buf.resize(width * height, C::default());        
    //     buf
    // }
}

/// A container for managing multiple sprites within a boundary.
#[derive(Clone, Debug, Default, defmt::Format)]
pub struct SpriteContainer<'a, C: PixelColor, const MAX_SPRITES: usize> 
    where 
        C: PixelColor, 
{
    boundary: Rectangle,
    sprites: Vec<Sprite<'a, C>, MAX_SPRITES>,
    _phantom: core::marker::PhantomData<C>,
    style: Option<PrimitiveStyle<C>>,
}

impl<'a, C: PixelColor + Default, const MAX_SPRITES: usize> SpriteContainer<'a, C, MAX_SPRITES> {
    /// Creates a new SpriteContainer with the given boundary.
    pub fn new(boundary: Rectangle) -> Self {
        let sprites = Vec::new();

        Self { 
            boundary, 
            sprites, 
            _phantom: core::marker::PhantomData,
            ..Default::default()
         }
    }

    /// Adds a sprite to the container.
    pub fn add_sprite(&mut self, sprite: Sprite<'a, C>) -> Result<(), Sprite<'a, C>> {
        self.sprites.push(sprite)
    }

    /// Updates the positions of all sprites, handling collisions and boundary bounces.
    pub fn update_positions(&mut self) {
        let max_idx = self.sprites.len();
        'outer: for i in 0..max_idx {
            let (left, right) = self.sprites.split_at_mut(i);
            if let Some((current_sprite, right)) = right.split_first_mut() {
                if current_sprite.is_moving() {
                    // Iterate over the remaining parts to find other elements matching the predicate
                    for other_sprite in left.iter().chain(right.iter()) {
                        if current_sprite.about_to_collide(other_sprite) {
                            if current_sprite.update_velocity(other_sprite) {
                                defmt::debug!("{} bounced off of {}", current_sprite.name, other_sprite.name);
                                continue 'outer;
                            } else {
                                info!("{} and {} hit with no bounce", current_sprite.name, other_sprite.name);
                            }
                        }
                    }
                }
            }
        }
        for current_sprite in self.sprites.iter_mut() {
            if current_sprite.is_moving() {
                current_sprite.move_object_bounded(&self.boundary);
            }
        }
    }
    
    /// Sets the style for the container's boundary.
    pub fn set_style(&mut self, style: Option<PrimitiveStyle<C>>) {
        self.style = style;
    }
    

}

impl<'a, C: PixelColor, const MAX_SPRITES: usize> Drawable for SpriteContainer<'a, C, MAX_SPRITES> {
    type Color = C;

    type Output = ();

    fn draw<D>(&self, target: &mut D) -> Result<Self::Output, D::Error>
    where
        D: DrawTarget<Color = Self::Color> {
        if let Some(s) = self.style {
            self.boundary.draw_styled(&s, target)?;
        }
        for sprite in self.sprites.iter() {
            sprite.draw(target)?;
        }
        Ok(())
    }
}


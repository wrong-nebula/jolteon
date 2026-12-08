        // The example serializes frames. The preceding frame has completed before these writes.
        #[cfg(target_os = "macos")]
        pub fn update_radiant_buffer(&mut self, patches: &[[f32; 4]]) -> Result<(), String> {
            let (_, _, buffer) = self.radiant.as_mut().ok_or("Radiant not installed")?;
            if buffer.len_bytes() != std::mem::size_of_val(patches) {
                return Err("Patch count changed".into());
            }
            buffer.as_mut_slice::<[f32; 4]>(patches.len()).copy_from_slice(patches);
            Ok(())
        }

        #[cfg(target_os = "macos")]
        pub fn move_cornell_emitter(&mut self, ctx: &GpuContext, vertices: &[[f32; 3]], x: f32) -> Result<(), String> {
            self.accel = ctx.device.build_triangle_acceleration_structure(&ctx.queue, vertices, vertices.len()/3)?;
            let lights = self.lights.as_mut_slice::<crate::upload::GpuLight>(self.num_lights as usize);
            if lights.len() != 2 || lights.iter().any(|light| light.pos_kind[3] != 5.) {
                return Err("Expected both sides of the Cornell mesh emitter".into());
            }
            for light in lights { light.pos_kind[0] = x; }
            Ok(())
        }

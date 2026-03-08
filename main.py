import sys
import os
import numpy as np
from vispy import scene, app
from vispy.color import Color
from PIL import Image
import sounddevice as sd


class PointCloudAudioVisualizer:
    def __init__(self, folder_path, sensitivity=100, jitter=2.0, rotation_speed=0.01, brightness=1.0, sampling_rate=0.01, dark_threshold=0.1, particle_size=2.0, exposure=1.0):
        self.folder_path = folder_path
        self.sensitivity = sensitivity
        self.jitter = jitter
        self.rotation_speed = rotation_speed
        self.brightness = brightness
        self.sampling_rate = sampling_rate
        self.dark_threshold = dark_threshold
        self.particle_size = particle_size
        self.exposure = exposure

        # Load images and create point cloud
        self.load_and_create_point_cloud()

        # Audio handling
        self.current_volume = 0
        self.audio_stream = None
        self.scatter = None

        # Mouse interaction
        self.mouse_down = False
        self.last_mouse_pos = None
        self.rotation_elev = 20
        self.rotation_azim = 45

        # Animation frame counter
        self._animation_frame = 0

        # Setup visualization
        self.setup_visualization()

    def load_images_from_folder(self):
        """Load all images from folder in alphabetical order"""
        image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.tif', '.webp'}
        image_files = []

        if not os.path.isdir(self.folder_path):
            raise ValueError(f"Folder not found: {self.folder_path}")

        for filename in sorted(os.listdir(self.folder_path)):
            if os.path.splitext(filename)[1].lower() in image_extensions:
                image_files.append(os.path.join(self.folder_path, filename))

        if not image_files:
            raise ValueError(f"No image files found in: {self.folder_path}")

        return image_files

    def process_image_to_points(self, image_path, z_offset):
        """Convert single image to point cloud"""
        img = Image.open(image_path)
        img = img.convert('RGB')

        # Rotate image 90 degrees clockwise
        img = img.rotate(-90, expand=False)
        img_array = np.array(img)
        height, width, _ = img_array.shape

        # Create 3D coordinates (centered at origin)
        x_coords = np.arange(width) - width / 2
        y_coords = np.arange(height) - height / 2

        # Create meshgrid
        xx, yy = np.meshgrid(x_coords, y_coords)
        zz = np.full_like(xx, z_offset, dtype=float)

        # Flatten to get all points
        all_positions = np.column_stack([
            xx.flatten(),
            yy.flatten(),
            zz.flatten()
        ])
        all_colors = img_array.reshape(-1, 3) / 255.0

        # Filter out dark pixels based on brightness threshold
        brightness = np.mean(all_colors, axis=1)
        non_dark_mask = brightness >= self.dark_threshold
        all_positions = all_positions[non_dark_mask]
        all_colors = all_colors[non_dark_mask]

        # Sample pixels based on sampling_rate
        total_points = len(all_positions)
        if total_points == 0:
            return np.array([]).reshape(0, 3).astype(np.float32), np.array([]).reshape(0, 3)

        sample_size = max(1, int(total_points * self.sampling_rate))
        sample_indices = np.random.choice(total_points, size=sample_size, replace=False)

        positions = all_positions[sample_indices].astype(np.float32)
        colors = all_colors[sample_indices]

        # Add random jitter within this slice
        positions[:, 2] += np.random.uniform(-self.jitter, self.jitter, size=len(positions))

        return positions, colors

    def load_and_create_point_cloud(self):
        """Load all images and create combined point cloud"""
        image_files = self.load_images_from_folder()

        all_positions_list = []
        all_colors_list = []

        # Spacing between image slices
        z_spacing = 15

        for i, image_path in enumerate(image_files):
            z_offset = i * z_spacing
            positions, colors = self.process_image_to_points(image_path, z_offset)
            all_positions_list.append(positions)
            all_colors_list.append(colors)

        # Combine all point clouds
        self.base_positions = np.vstack(all_positions_list).astype(np.float32)
        self.base_colors = np.vstack(all_colors_list)

        # Apply brightness adjustment to base colors
        self.base_colors = np.clip(self.base_colors * self.brightness, 0, 1)

        # Current colors start at base
        self.colors = self.base_colors.copy()

        # Current positions start at base
        self.positions = self.base_positions.copy()

        # Calculate distances from center for each particle
        self.distances = np.linalg.norm(self.base_positions, axis=1)
        self.max_distance = np.max(self.distances) if len(self.distances) > 0 else 1


    def audio_callback(self, indata, frames, time_info, status):
        """Callback for audio input"""
        # Calculate RMS (volume)
        rms = np.sqrt(np.mean(indata**2))
        self.current_volume = rms * 1000

    def start_audio_capture(self):
        """Start capturing audio from microphone"""
        blocksize = 2048
        samplerate = 44100

        self.audio_stream = sd.InputStream(
            channels=1,
            samplerate=samplerate,
            blocksize=blocksize,
            callback=self.audio_callback
        )

        self.audio_stream.start()

    def setup_visualization(self):
        """Setup Vispy GPU-accelerated 3D visualization"""
        # Create canvas with black background
        self.canvas = scene.SceneCanvas(keys='interactive', show=False, bgcolor='black')
        self.canvas.size = (1200, 900)

        # Create 3D view
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.TurntableCamera(
            elevation=self.rotation_elev,
            azimuth=self.rotation_azim,
            distance=500
        )

        # Add Markers visual for point cloud
        # Apply exposure and tone mapping
        exposed_colors = self.colors * self.exposure
        tone_mapped = exposed_colors / (1.0 + exposed_colors)
        # Convert colors to RGBA (add alpha channel)
        colors_rgba = np.column_stack([
            np.clip(tone_mapped, 0, 1),
            np.ones(len(self.colors))
        ])

        self.scatter = scene.visuals.Markers()
        self.scatter.set_data(
            pos=self.positions,
            size=self.particle_size,
            face_color=colors_rgba,
            edge_color=None
        )
        self.view.add(self.scatter)

        # Set camera limits based on point cloud extent
        x_range = self.base_positions[:, 0].max() - self.base_positions[:, 0].min()
        y_range = self.base_positions[:, 1].max() - self.base_positions[:, 1].min()
        z_range = self.base_positions[:, 2].max() - self.base_positions[:, 2].min()

        mid_x = (self.base_positions[:, 0].max() + self.base_positions[:, 0].min()) * 0.5
        mid_y = (self.base_positions[:, 1].max() + self.base_positions[:, 1].min()) * 0.5
        mid_z = (self.base_positions[:, 2].max() + self.base_positions[:, 2].min()) * 0.5

        # Center camera at data center
        self.view.camera.center = (mid_x, mid_y, mid_z)

        # Setup manual rotation if rotation speed is 0
        if self.rotation_speed == 0:
            self.canvas.events.mouse_press.connect(self.on_mouse_press)
            self.canvas.events.mouse_release.connect(self.on_mouse_release)
            self.canvas.events.mouse_move.connect(self.on_mouse_motion)
            self.canvas.events.key_press.connect(self.on_key_press)

    def on_mouse_press(self, event):
        """Handle mouse button press"""
        if event.button == 1:  # Left mouse button
            self.mouse_down = True
            self.last_mouse_pos = event.pos.copy()

    def on_mouse_release(self, event):
        """Handle mouse button release"""
        self.mouse_down = False
        self.last_mouse_pos = None

    def on_mouse_motion(self, event):
        """Handle mouse motion for rotation"""
        if self.mouse_down and self.last_mouse_pos is not None:
            current_pos = event.pos
            dx = current_pos[0] - self.last_mouse_pos[0]
            dy = current_pos[1] - self.last_mouse_pos[1]

            # Update rotation based on mouse movement
            self.rotation_azim += dx * 0.5
            self.rotation_elev = np.clip(self.rotation_elev + dy * 0.5, -90, 90)

            # Update camera
            self.view.camera.elevation = self.rotation_elev
            self.view.camera.azimuth = self.rotation_azim
            self.last_mouse_pos = current_pos.copy()

    def on_key_press(self, event):
        """Handle keyboard input for rotation"""
        if event.key == 'Left':
            self.rotation_azim -= 5
            self.view.camera.azimuth = self.rotation_azim
        elif event.key == 'Right':
            self.rotation_azim += 5
            self.view.camera.azimuth = self.rotation_azim
        elif event.key == 'Up':
            self.rotation_elev = np.clip(self.rotation_elev + 5, -90, 90)
            self.view.camera.elevation = self.rotation_elev
        elif event.key == 'Down':
            self.rotation_elev = np.clip(self.rotation_elev - 5, -90, 90)
            self.view.camera.elevation = self.rotation_elev

    def update_animation(self):
        """Update animation based on audio volume"""
        # Calculate expansion factor from current volume
        expansion_factor = self.current_volume * self.sensitivity

        # Calculate direction vectors from center (base positions)
        directions = self.base_positions.copy()
        distances_with_keepdims = np.linalg.norm(directions, axis=1, keepdims=True)

        # Avoid division by zero for center point
        distances_with_keepdims[distances_with_keepdims == 0] = 1
        unit_directions = directions / distances_with_keepdims

        # Update positions: base + direction * expansion
        positions = self.base_positions + unit_directions * expansion_factor

        # Calculate distance factor for sound sensitivity (closer to center = more sensitive)
        distance_factor = 1 - (self.distances / (self.max_distance + 1e-6))

        # Modulate brightness based on volume and distance
        volume_factor = np.sqrt(self.current_volume / 10.0)  # Normalize and amplify volume
        brightness_modulation = 1 + (volume_factor * distance_factor * 5)  # Up to 6x brightness at center
        modulated_colors = self.base_colors * brightness_modulation[:, np.newaxis]

        # Shift color towards red based on volume and distance
        red_shift = volume_factor * distance_factor * 2.0  # Red shift intensity
        modulated_colors[:, 0] = np.clip(modulated_colors[:, 0] + red_shift, 0, 1)  # Increase red
        modulated_colors[:, 1] = np.clip(modulated_colors[:, 1] * (1 - red_shift * 0.7), 0, 1)  # Decrease green
        modulated_colors[:, 2] = np.clip(modulated_colors[:, 2] * (1 - red_shift * 0.7), 0, 1)  # Decrease blue

        self.colors = np.clip(modulated_colors, 0, 1)

        # Apply slow rotation around Y axis if rotation_speed > 0
        if self.rotation_speed > 0:
            self._animation_frame += 1
            angle = self._animation_frame * self.rotation_speed
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)

            rotated_positions = positions.copy()
            rotated_positions[:, 0] = positions[:, 0] * cos_a - positions[:, 2] * sin_a
            rotated_positions[:, 2] = positions[:, 0] * sin_a + positions[:, 2] * cos_a

            self.positions = rotated_positions
        else:
            self.positions = positions

        # Apply exposure and tone mapping for HDR effect
        exposed_colors = self.colors * self.exposure
        # Reinhard tone mapping: compresses values > 1 smoothly
        tone_mapped = exposed_colors / (1.0 + exposed_colors)

        # Convert colors to RGBA for Vispy
        colors_rgba = np.column_stack([
            np.clip(tone_mapped, 0, 1),
            np.ones(len(self.colors))
        ])

        # Update scatter plot with new positions and colors
        self.scatter.set_data(
            pos=self.positions,
            size=self.particle_size,
            face_color=colors_rgba
        )

    def run(self):
        """Run the visualizer"""
        # Start audio capture
        self.start_audio_capture()

        # Setup animation timer
        timer = app.Timer(interval=0.05)  # 50ms = 20 FPS
        timer.connect(lambda event: self.update_animation())
        timer.start()

        # Show canvas and start event loop
        self.canvas.show()
        app.run()

        # Cleanup
        if self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <folder_path> [options]")
        print("Example: python main.py ./xray_slices/")
        print("\nOptions:")
        print("  --sensitivity FLOAT    Audio sensitivity (default: 5)")
        print("  --jitter FLOAT         Initial displacement jitter (default: 2.0)")
        print("  --rotation FLOAT       Rotation speed (default: 0.01, set to 0 for manual)")
        print("  --brightness FLOAT     Brightness multiplier (default: 1.0)")
        print("  --sampling FLOAT       Sampling rate for pixels (0-1, default: 0.01)")
        print("  --dark-threshold FLOAT Dark pixel threshold (0-1, default: 0.1)")
        print("  --particle-size FLOAT  Particle size in pixels (default: 2.0)")
        print("  --exposure FLOAT       HDR exposure (default: 1.0, higher = brighter)")
        sys.exit(1)

    folder_path = sys.argv[1]

    # Parse optional parameters
    sensitivity = 5
    jitter = 2.0
    rotation_speed = 0.01
    brightness = 1.0
    sampling_rate = 0.01
    dark_threshold = 0.1
    particle_size = 2.0
    exposure = 1.0

    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == '--sensitivity' and i + 1 < len(sys.argv):
            sensitivity = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--jitter' and i + 1 < len(sys.argv):
            jitter = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--rotation' and i + 1 < len(sys.argv):
            rotation_speed = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--brightness' and i + 1 < len(sys.argv):
            brightness = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--sampling' and i + 1 < len(sys.argv):
            sampling_rate = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--dark-threshold' and i + 1 < len(sys.argv):
            dark_threshold = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--particle-size' and i + 1 < len(sys.argv):
            particle_size = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--exposure' and i + 1 < len(sys.argv):
            exposure = float(sys.argv[i + 1])
            i += 2
        else:
            i += 1

    try:
        visualizer = PointCloudAudioVisualizer(
            folder_path,
            sensitivity=sensitivity,
            jitter=jitter,
            rotation_speed=rotation_speed,
            brightness=brightness,
            sampling_rate=sampling_rate,
            dark_threshold=dark_threshold,
            particle_size=particle_size,
            exposure=exposure
        )
        visualizer.run()
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

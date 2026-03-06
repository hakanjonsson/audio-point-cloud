import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
import sounddevice as sd


class PointCloudAudioVisualizer:
    def __init__(self, image_path, sensitivity=100):
        self.image_path = image_path
        self.sensitivity = sensitivity

        # Load image and create point cloud
        self.load_and_create_point_cloud()

        # Audio handling
        self.current_volume = 0
        self.audio_stream = None
        self.scatter = None

        # Setup visualization
        self.setup_visualization()

    def load_and_create_point_cloud(self):
        """Load image and convert to point cloud"""
        img = Image.open(self.image_path)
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
        zz = np.zeros_like(xx)

        # Flatten to get all points
        all_positions = np.column_stack([
            xx.flatten(),
            yy.flatten(),
            zz.flatten()
        ])
        all_colors = img_array.reshape(-1, 3) / 255.0

        # Sample 2% of particles
        total_points = len(all_positions)
        sample_size = max(1, int(total_points * 0.02))
        sample_indices = np.random.choice(total_points, size=sample_size, replace=False)

        self.base_positions = all_positions[sample_indices].astype(np.float32)
        self.colors = all_colors[sample_indices]

        # Add random Z spread
        self.base_positions[:, 2] = np.random.uniform(-5, 5, size=len(self.base_positions))

        # Current positions start at base
        self.positions = self.base_positions.copy()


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
        """Setup matplotlib 3D visualization"""
        self.fig = plt.figure(figsize=(12, 9))
        self.fig.patch.set_facecolor('black')
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('black')

        # Create scatter plot with small point size
        self.scatter = self.ax.scatter(
            self.positions[:, 0],
            self.positions[:, 1],
            self.positions[:, 2],
            c=self.colors,
            s=0.5,
            marker='.'
        )

        # Remove all axis visualization
        self.ax.xaxis.pane.fill = False
        self.ax.yaxis.pane.fill = False
        self.ax.zaxis.pane.fill = False
        self.ax.xaxis.pane.set_edgecolor('none')
        self.ax.yaxis.pane.set_edgecolor('none')
        self.ax.zaxis.pane.set_edgecolor('none')
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_zticks([])
        self.ax.grid(False)

        # Set fixed view angle (looking down at XY plane)
        self.ax.view_init(elev=90, azim=0)

        # Set limits to fill frame with image
        x_range = self.base_positions[:, 0].max() - self.base_positions[:, 0].min()
        y_range = self.base_positions[:, 1].max() - self.base_positions[:, 1].min()

        mid_x = (self.base_positions[:, 0].max() + self.base_positions[:, 0].min()) * 0.5
        mid_y = (self.base_positions[:, 1].max() + self.base_positions[:, 1].min()) * 0.5
        mid_z = 0

        self.ax.set_xlim(mid_x - x_range/2.1, mid_x + x_range/2.1)
        self.ax.set_ylim(mid_y - y_range/2.1, mid_y + y_range/2.1)
        self.ax.set_zlim(-100, 100)

    def update_animation(self, frame):
        """Update animation based on audio volume"""
        # Calculate expansion factor from current volume
        expansion_factor = self.current_volume * self.sensitivity

        # Calculate direction vectors from center (base positions)
        directions = self.base_positions.copy()
        distances = np.linalg.norm(directions, axis=1, keepdims=True)

        # Avoid division by zero for center point
        distances[distances == 0] = 1
        unit_directions = directions / distances

        # Update positions: base + direction * expansion
        positions = self.base_positions + unit_directions * expansion_factor

        # Apply slow rotation around Y axis
        angle = frame * 0.01  # Slow rotation speed
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        rotated_positions = positions.copy()
        rotated_positions[:, 0] = positions[:, 0] * cos_a - positions[:, 2] * sin_a
        rotated_positions[:, 2] = positions[:, 0] * sin_a + positions[:, 2] * cos_a

        self.positions = rotated_positions

        # Update scatter plot with new positions
        self.scatter._offsets3d = (
            self.positions[:, 0],
            self.positions[:, 1],
            self.positions[:, 2]
        )

        # Force canvas redraw
        self.fig.canvas.draw_idle()

        return []

    def run(self):
        """Run the visualizer"""
        # Start audio capture
        self.start_audio_capture()

        # Setup animation
        ani = FuncAnimation(
            self.fig,
            self.update_animation,
            interval=50,  # 20 FPS
            blit=False
        )

        plt.show()

        # Cleanup
        if self.audio_stream:
            self.audio_stream.stop()
            self.audio_stream.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <image_path>")
        print("Example: python main.py image.png")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        visualizer = PointCloudAudioVisualizer(image_path, sensitivity=30)
        visualizer.run()
    except FileNotFoundError:
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

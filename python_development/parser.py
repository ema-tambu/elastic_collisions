import re
import ast
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import imageio.v2 as imageio

class SimulationVisualizer:
    def __init__(self, width=10, height=5, radius=0.3):
        # Assuming the table is centered at (0,0)
        self.width = width
        self.height = height
        self.left = -width / 2
        self.right = width / 2
        self.bottom = -height / 2
        self.top = height / 2
        self.radius = radius

    def parse_log(self, filepath: str) -> list:
        """Parses the txt file to extract global_status dictionaries."""
        print(f"Parsing log file: {filepath}...")
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        # Clean up non-breaking spaces that often happen in copy-pastes
        content = content.replace('\xa0', ' ')

        # Regex to find all global_status dictionary blocks
        pattern = r"global_status\s*=\s*(\{.*?\})"
        matches = re.findall(pattern, content, re.DOTALL)

        parsed_data = []
        for match in matches:
            try:
                # ast.literal_eval safely parses the string as a Python dict
                data_dict = ast.literal_eval(match)
                parsed_data.append(data_dict)
            except Exception as e:
                print(f"Error parsing a dictionary block: {e}")

        print(f"Found {len(parsed_data)} frames.")
        return parsed_data

    def plot_frame(self, data: dict, output_dir: str = ".") -> str:
        """Plots a single frame based on the parsed dictionary state."""
        step = data.get('step', 0)

        # 1. Create figure and axis
        fig, ax = plt.subplots(figsize=(9, 6))

        # 2. Draw table
        table_rect = patches.Rectangle(
            (self.left, self.bottom), self.width, self.height,
            linewidth=1, edgecolor='black', facecolor='green'
        )
        ax.add_patch(table_rect)

        # 3. Draw disks dynamically based on keys in the dictionary
        cmap = plt.get_cmap('tab20')
        disk_indices = sorted(list(set([
            int(k.split('_')[1]) for k in data.keys() if k.startswith('disk_')
        ])))

        for i in disk_indices:
            pos_key = f'disk_{i}_pos'
            vel_key = f'disk_{i}_vel'

            if pos_key not in data:
                continue

            pos = data[pos_key]
            vel = data.get(vel_key, [0.0, 0.0])

            color = cmap(i % cmap.N)
            circle = patches.Circle(
                (pos[0], pos[1]), self.radius,
                facecolor=color, edgecolor='black', alpha=0.8
            )
            ax.add_patch(circle)

            # Draw ID number
            ax.text(
                pos[0], pos[1], str(i),
                ha='center', va='center',
                color='white', fontsize=9, fontweight='bold'
            )

            # 4. Check Velocity Condition
            speed = np.linalg.norm(vel)
            if speed > 1e-12:
                ax.arrow(
                    pos[0], pos[1],
                    vel[0]/10, vel[1]/10,
                    head_width=0.1, head_length=0.1,
                    fc='red', ec='red'
                )

        # 5. Set axis limits and aspect ratio
        ax.set_xlim(self.left - 0.1, self.right + 0.1)
        ax.set_ylim(self.bottom - 0.1, self.top + 0.1)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f"Simulation Step: {step} | Energy: {data.get('energy', 0.0):.4f}")

        # 6. File Saving Logic
        filename = os.path.join(output_dir, f"table_state_{step:03d}.png")
        plt.savefig(filename, dpi=300)

        # 7. CRITICAL: Close the figure
        plt.close(fig)
        return filename

    def create_slow_gif(self, image_files: list, output_filename: str = "simulation.gif", fps: int = 2, pause_seconds: int = 2):
        """Combines image files into a GIF with pauses at the start and end."""
        print(f"Creating GIF at {fps} fps with {pause_seconds}s pauses...")
        if not image_files:
            return

        images = []
        pause_frames = fps * pause_seconds

        for i, filename in enumerate(image_files):
            img = imageio.imread(filename)

            # Duplicate first frame for the starting pause
            if i == 0:
                for _ in range(pause_frames):
                    images.append(img)

            # Add normal frame
            images.append(img)

            # Duplicate last frame for the ending pause
            if i == len(image_files) - 1:
                for _ in range(pause_frames):
                    images.append(img)

        # Convert fps to duration in milliseconds for imageio
        duration = 1000 / fps
        imageio.mimsave(output_filename, images, duration=duration)
        print(f"GIF successfully saved as {output_filename}!")


if __name__ == "__main__":
    # 1. Initialize our visualizer class
    visualizer = SimulationVisualizer(width=10, height=5, radius=0.2)

    # 2. Parse the text file (Make sure 'simulation_output.txt' matches your file name)
    log_file = "/home/tambu-pc/CLionProjects/elastic_collisions/simulation_output.txt"
    parsed_frames = visualizer.parse_log(log_file)

    # 3. Generate PNGs
    generated_images = []
    for frame_data in parsed_frames:
        img_path = visualizer.plot_frame(frame_data)
        generated_images.append(img_path)

    # 4. Generate the GIF (2 FPS, 2 seconds pause)
    visualizer.create_slow_gif(generated_images, output_filename="collision_slow.gif", fps=2, pause_seconds=0)

    # 5. Optional: Clean up generated PNG files
    for img_file in generated_images:
        os.remove(img_file)
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import imageio.v2 as imageio

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'build')))
import billiard_sim

class SimulationVisualizer:
    def __init__(self, width=10, height=5, radius=0.2):
        # Assuming the table is centered at (0,0)
        self.width = width
        self.height = height
        self.left = -width / 2
        self.right = width / 2
        self.bottom = -height / 2
        self.top = height / 2
        self.radius = radius

    def plot_frame(self, state_obj, output_dir: str = ".") -> str:
        """Plots a single frame based on the StepState object from C++."""
        step = state_obj.step

        # 1. Create figure and axis
        fig, ax = plt.subplots(figsize=(9, 6))

        # 2. Draw table
        table_rect = patches.Rectangle(
            (self.left, self.bottom), self.width, self.height,
            linewidth=1, edgecolor='black', facecolor='green'
        )
        ax.add_patch(table_rect)

        # 3. Draw disks dynamically based on the state_obj.disks list
        cmap = plt.get_cmap('tab20')
        
        # Loop directly through the C++ DiskState objects
        for i, disk in enumerate(state_obj.disks):
            pos = disk.pos
            vel = disk.vel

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
        ax.set_title(f"Simulation Step: {step} | Energy: {state_obj.energy:.4f}")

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

    def postprocessing(self, history: list):
        """Post-processes the history of states to create a GIF."""
        images = [self.plot_frame(state) for state in history]
        # simulations are saved as sim_{i}.gif.
        # check if sim_{i}.gif already exists, if so, increment i until we find a free name.
        i = 1
        while os.path.exists(f"sim_{i}.gif"):
            i += 1
        self.create_slow_gif(images, output_filename=f"sim_{i}.gif", fps=2, pause_seconds=2)
        for img in images: os.remove(img)

def test_1():
    visualizer = SimulationVisualizer(width=10, height=5, radius=0.2)

    # Create the C++ Table object directly in Python
    table = billiard_sim.Table(width=10.0, height=5.0)

    # Add disks dynamically
    table.add_disk(radius=0.2, x=-1.0, y=0.0, vx=3.5355339059327378, vy=3.0355339059327373, mass=1.0) # Disk 0
    table.add_disk(radius=0.2, x=0.0, y=1.0, vx=0.0, vy=0.5, mass=1.0)  # Disk 1

    # Power is between 0 and 1, angle is in degrees
    history_1 = table.kick_disk(disk_index=0, power=0.0, angle_deg=0.0)
    visualizer.postprocessing(history_1)

    # Power is between 0 and 1, angle is in degrees
    history_2 = table.kick_disk(disk_index=1, power=1.0, angle_deg=325.0)
    visualizer.postprocessing(history_2)

def test_2():
    
    visualizer = SimulationVisualizer(width=10, height=5, radius=0.2)
    table = billiard_sim.Table(width=10.0, height=5.0)

    table.add_disk(radius=0.2, x=-1.0, y=0.05, vx=5.0, vy=0.0, mass=1.0) # Disk 0
    table.add_disk(radius=0.2, x=1.0, y=-0.05, vx=-5.0, vy=0.0, mass=1.0)  # Disk 1

    history_1 = table.kick_disk(disk_index=0, power=0.0, angle_deg=0.0)
    visualizer.postprocessing(history_1)

def test_3():
    visualizer = SimulationVisualizer(width=10, height=5, radius=0.2)
    table = billiard_sim.Table(width=10.0, height=5.0)

    table.add_disk(radius=0.2, x=-1.0, y=0.0, vx=5.0, vy=0.0, mass=1.0) # Disk 0
    table.add_disk(radius=0.2, x=1.0, y=0.0, vx=-5.0, vy=0.0, mass=1.0)  # Disk 1
    table.add_disk(radius=0.2, x=1.0, y=1.0, vx=-5.0, vy=0.0, mass=1.0)  # Disk 2
    table.add_disk(radius=0.2, x=-1.0, y=1.0, vx=5.0, vy=0.0, mass=1.0)  # Disk 3

    history_1 = table.kick_disk(disk_index=0, power=0.0, angle_deg=0.0)
    visualizer.postprocessing(history_1)

def test4():
    visualizer = SimulationVisualizer(width=10, height=5, radius=0.2)
    table = billiard_sim.Table(width=10.0, height=5.0)

    table.add_disk(radius=0.2, x=-1.0, y=0.0, vx=0.0, vy=0.0, mass=1.0) # Disk 0
    table.add_disk(radius=0.2, x=1.0, y=0.0, vx=0.0, vy=0.0, mass=1.0)  # Disk 1
    
    table.add_disk(radius=0.2, x=-1.0, y=1.0, vx=0.0, vy=0.0, mass=1.0)  # Disk 2
    table.add_disk(radius=0.2, x=1.0, y=1.0, vx=0.0, vy=0.0, mass=1.0)  # Disk 3
    
    table.add_disk(radius=0.2, x=-1.0, y=-1.0, vx=0.0, vy=0.0, mass=1.0)  # Disk 4
    table.add_disk(radius=0.2, x=1.0, y=-1.0, vx=0.0, vy=0.0, mass=1.0)  # Disk 5

    table.add_disk(radius=0.2, x=-2.0, y=0.0, vx=0.0, vy=0.0, mass=1.0)  # Disk 6
    table.add_disk(radius=0.2, x=2.0, y=0.0, vx=0.0, vy=0.0, mass=1.0)  # Disk 7

    table.add_disk(radius=0.2, x=0.0, y=0.0, vx=0.0, vy=0.0, mass=0.5)  # Disk 8 (small disk)

    history_1 = table.kick_disk(disk_index=0, power=1.0, angle_deg=5.0)
    visualizer.postprocessing(history_1)

    history_2 = table.kick_disk(disk_index=5, power=1.0, angle_deg=185.0)
    visualizer.postprocessing(history_2)

def launch_tests():

    # OK
    try:
        test_1()
    except Exception as e:
        print(f"An error occurred in test_1: {e}")
    
    # OK
    # try:
    #     test_2()
    # except Exception as e:
    #     print(f"An error occurred in test_2: {e}")
    
    # OK 
    # try:
    #     test_3()
    # except Exception as e:
    #     print(f"An error occurred in test_3: {e}")

    # try:
    #     test4()
    # except Exception as e:
    #     print(f"An error occurred in test_4: {e}")

if __name__ == "__main__":

    launch_tests()

    print("All tests completed successfully!")
    
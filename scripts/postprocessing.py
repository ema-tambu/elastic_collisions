import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import sys
import configparser

def create_simulation_gif(csv_filepath, output_filepath, width=10.0, height=5.0):
    print(f"Reading data from {csv_filepath}...")
    
    # Load the C++ CSV output
    try:
        df = pd.read_csv(csv_filepath)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_filepath}. Run the C++ engine first!")
        return

    # Extract unique events
    events = df['event_id'].unique()
    num_events = len(events)
    print(f"Found {num_events} distinct collision events.")

    # Setup the Figure and Axes
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # Table boundaries
    left, right = -width / 2.0, width / 2.0
    bottom, top = -height / 2.0, height / 2.0
    
    # Colormap exactly as it was in the original Python code
    cmap = plt.get_cmap('tab20')

    def update(frame_idx):
        ax.clear()
        
        # Get data for the current event
        event_id = events[frame_idx]
        event_data = df[df['event_id'] == event_id]
        global_time = event_data['global_time'].iloc[0]
        
        # Format the title with the physical time
        ax.set_title(f"Event: {event_id}  |  Physical Time: t = {global_time:.4f} s", 
                     fontweight='bold', pad=15)
        
        # Draw the Table
        table_rect = patches.Rectangle(
            (left, bottom), width, height, 
            linewidth=1, edgecolor='black', facecolor='green'
        )
        ax.add_patch(table_rect)
        
        # Draw the Disks
        for _, row in event_data.iterrows():
            disk_id = int(row['disk_id'])
            x, y = row['x'], row['y']
            vx, vy = row['vx'], row['vy']
            radius = row['radius']
            
            # Disk body
            color = cmap(disk_id % cmap.N)
            circle = patches.Circle(
                (x, y), radius, 
                facecolor=color, edgecolor='black', alpha=0.8, zorder=2
            )
            ax.add_patch(circle)
            
            # Disk ID Label
            ax.text(
                x, y, str(disk_id), 
                ha='center', va='center',
                color='white', fontsize=9, fontweight='bold', zorder=3
            )
            
            # Velocity Vector (Scaled by 10, identical to original logic)
            speed = np.hypot(vx, vy)
            if speed > 1e-12:
                ax.arrow(
                    x, y, 
                    vx / 10.0, vy / 10.0,
                    head_width=0.1, head_length=0.1, 
                    fc='red', ec='red', zorder=4
                )
                
        # Format axes
        ax.set_xlim(left - 0.1, right + 0.1)
        ax.set_ylim(bottom - 0.1, top + 0.1)
        ax.set_aspect('equal', adjustable='box')

    # Animate
    print(f"Rendering GIF frames...")
    ani = FuncAnimation(fig, update, frames=num_events, repeat=True)

    # Export
    ani.save(output_filepath, writer='pillow', fps=2)
    print(f"Successfully saved animation to: {output_filepath}")
    
    # Close the figure to free memory
    plt.close(fig)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 postprocessing.py <path_to_config.ini>")
        sys.exit(1)

    ini_filepath = sys.argv[1]
    
    # Read the INI file
    config = configparser.ConfigParser()
    config.read(ini_filepath)
    
    try:
        csv_input = config['Output']['csv_file']
        gif_output = config['Output']['gif_file']
        
        # Read table dimensions to keep the plot correctly sized
        width = float(config['Table'].get('width', 10.0))
        height = float(config['Table'].get('height', 5.0))
        
        create_simulation_gif(csv_input, gif_output, width, height)
    except KeyError as e:
        print(f"Error: Missing configuration key in INI file: {e}")
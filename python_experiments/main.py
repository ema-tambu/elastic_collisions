import numpy as np
# import math
from typing import List, Tuple, Union
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

default_dtype = np.longdouble

class Disk():
    def __init__(self, 
                 radius=1.0, 
                 position=(0.0, 0.0),
                 velocity=(0.0, 0.0),
                 mass=1.0):
        self.radius = radius
        self.center = np.array(position)
        self.velocity = np.array(velocity)
        self.mass = mass

    def velocity_norm(self):
        return np.linalg.norm(self.velocity)

class CollisionEngine():
    """
    A class to handle collision detection and response between disks and walls.
    """
    def __init__(self, 
                 friction_coefficient=0.1, 
                 gravity_acceleration=9.80665,
                 eps_tolerance=1e-10):
        self.mu = friction_coefficient
        self.g = gravity_acceleration
        self.eps_tol = eps_tolerance

    # functions for collision wall - disk
    def circle_centers_tangent_to_wall_on_line(
        self,
        wall_line: np.ndarray,
        constraint_line: np.ndarray,
        r: float,
        tol: float = 1e-12
    ) -> List[Tuple[float, float]]:
        """
        Return list of (x_c, y_c) centers of circle(s) of radius r that are
        tangent to line W: a_w x + b_w y + c_w = 0 and whose center lies on
        line t: a_t x + b_t y + c_t = 0.

        The result can have 0, 1 or 2 points. Raises ValueError for degenerate inputs.
        """
        a_w, b_w, c_w = wall_line
        a_t, b_t, c_t = constraint_line

        # sanity
        if r < 0:
            raise ValueError("radius must be non-negative")
        if abs(a_w) < tol and abs(b_w) < tol:
            raise ValueError("wall line W is invalid (a_w and b_w both zero)")
        if abs(a_t) < tol and abs(b_t) < tol:
            raise ValueError("constraint line t is invalid (a_t and b_t both zero)")
        
        # The distance from a point (x,y) to wall_line must equal r
        # |a_w*x + b_w*y + c_w| / sqrt(a_w^2 + b_w^2) = r
        # => a_w*x + b_w*y + c_w = ± r * sqrt(a_w^2 + b_w^2)
        
        L_w = np.sqrt(a_w**2 + b_w**2)
        target_distance = r * L_w
        
        # We have two cases: positive and negative distance
        solutions = []
        
        # Case 1: a_w*x + b_w*y + c_w = +target_distance
        # Case 2: a_w*x + b_w*y + c_w = -target_distance
        
        for sign in [+1, -1]:
            # Create the shifted line equation: a_w*x + b_w*y + (c_w - sign*target_distance) = 0
            shifted_line = np.array([a_w, b_w, c_w - sign * target_distance])
            
            # Find intersection between constraint_line and shifted_line
            # Solve the system:
            # a_t*x + b_t*y + c_t = 0
            # a_w*x + b_w*y + (c_w - sign*target_distance) = 0
            
            # Matrix form: [[a_t, b_t], [a_w, b_w]] * [x, y]^T = [-c_t, -(c_w - sign*target_distance)]^T
            A = np.array([[a_t, b_t], [a_w, b_w]])
            b = np.array([-c_t, -(c_w - sign * target_distance)])
            
            try:
                # Check if the system is solvable
                det = a_t * b_w - a_w * b_t
                if abs(det) < tol:
                    # Lines are parallel or coincident
                    continue
                
                solution = np.linalg.solve(A, b)
                x, y = solution[0], solution[1]
                
                # Verify the solution satisfies both equations (accounting for floating point errors)
                if (abs(a_t*x + b_t*y + c_t) < tol and 
                    abs(a_w*x + b_w*y + c_w - sign * target_distance) < tol):
                    solutions.append((x, y))
                    
            except np.linalg.LinAlgError:
                continue
        
        # Remove duplicates (can happen when lines are exactly r distance apart in certain configurations)
        unique_solutions = []
        for sol in solutions:
            is_duplicate = False
            for existing in unique_solutions:
                if np.linalg.norm(np.array(sol) - np.array(existing)) < tol:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_solutions.append(sol)
        
        return unique_solutions

    def travel_with_friction(
            self, 
            A: Tuple[float,float],
            B: Tuple[float,float],
            v: Tuple[float,float],
            mu: float,
            g: float
        ) -> Union[float, Tuple[Tuple[float,float], float]]:
        """
        A=(xA,yA), B=(xB,yB), v=(vx,vy). Returns:
        - time (float) if reaches B, or
        - ((xB',yB'), time_to_stop) if it stops before B.
        """
        xA,yA = A; xB,yB = B; vx,vy = v
        dx,dy = xB-xA, yB-yA
        v0 = np.sqrt(vx*vx + vy*vy)
        if v0 == 0:
            return 0.0 if dx==0 and dy==0 else ((xA,yA), 0.0)
        ux,uy = vx/v0, vy/v0
        s_target = dx*ux + dy*uy            # signed distance along velocity direction
        if s_target <= 0:                    # B is at or behind A in motion direction
            return float('inf') if s_target < 0 else 0.0
        a = mu * g
        if a <= 0:                           # no deceleration
            return s_target / v0
        disc = v0*v0 - 2*a*s_target
        if disc >= 0:                        # can reach B
            return (v0 - np.sqrt(disc)) / a
        # cannot reach B: compute stopping point and time to stop
        s_stop = v0*v0 / (2*a)
        t_stop = v0 / a
        x_stop = xA + ux * s_stop
        y_stop = yA + uy * s_stop
        return ((x_stop, y_stop), t_stop)

    def collision_disk_line(self, disk, line):
        """
        This function computes the length and the time of collision for
         a disk with a given trajectory and a given line, which is the 
         line of a wall.
        """
        A = disk.center
        V = disk.velocity
        # compute the line parallel to V that passes through A
        trajectory_line = np.array([-V[1], V[0], V[1]*A[0] - V[0]*A[1]]) 
        
        try:
            B1, B2 = self.circle_centers_tangent_to_wall_on_line(line, trajectory_line, disk.radius)
            # choose the B that is closer to A
            if np.linalg.norm(B1 - A) < np.linalg.norm(B2 - A):
                B = B1
            else:
                B = B2
        except:
            B = self.circle_centers_tangent_to_wall_on_line(line, trajectory_line, disk.radius)
        
        if not B:
            return float('inf')  # no intersection, no collision
        
        try:
            t = self.travel_with_friction(A, B, V, self.mu, self.g)
            # check if t is a float or a tuple
            if isinstance(t, tuple) or t <= self.eps_tol:
                return float('inf') # stops before reaching the wall
            return t
        except:
            B_prime, t = self.travel_with_friction(A, B, V, self.mu, self.g)
            return float('inf')

    # functions for collision disk - disk
    def intersect_line_circle(self, line, circumference):
        a, b, c = line
        xc, yc, r = circumference
        if a == b == 0: return []  # Invalid line
        if b != 0:
            # Express y in terms of x: y = (-a*x - c)/b
            def y(x): return (-a*x - c)/b
            A = a**2/b**2 + 1
            B = 2*a*c/b**2 + 2*a*yc/b - 2*xc
            C = c**2/b**2 + 2*c*yc/b + xc**2 + yc**2 - r**2
            D = B**2 - 4*A*C
            if D < 0: return []
            x1 = (-B - np.sqrt(D)) / (2*A)
            x2 = (-B + np.sqrt(D)) / (2*A)
            return [(x1, y(x1))] if D == 0 else [(x1, y(x1)), (x2, y(x2))]
        else:
            # Vertical line: x = -c/a
            x = -c/a
            D = r**2 - (x - xc)**2
            if D < 0: return []
            y1 = yc - np.sqrt(D)
            y2 = yc + np.sqrt(D)
            return [(x, y1)] if D == 0 else [(x, y1), (x, y2)]

    def collision_disk_disk(self, diskA, diskB):
        """
        This function computes the length and the time of collision for
            two disks with given trajectories.
        It handles the case in which diskB is stationary or moving.
        """
        assert diskA is not diskB, "collision_disk_disk: diskA and diskB must be different disks"
        assert diskA.velocity_norm() > self.eps_tol, "collision_disk_disk: diskA must be moving"

        # create local copies to avoid modifying the original disks
        diskA = Disk(radius=diskA.radius, position=diskA.center.copy(), velocity=diskA.velocity.copy(), mass=diskA.mass)
        diskB = Disk(radius=diskB.radius, position=diskB.center.copy(), velocity=diskB.velocity.copy(), mass=diskB.mass)

        # if both disks are moving, we change the reference frame to make diskB stationary
        # and we modify the velocity of diskA accordingly
        if diskB.velocity_norm() > self.eps_tol:
            V_rel = diskA.velocity - diskB.velocity
            if np.linalg.norm(V_rel) < self.eps_tol:
                return float('inf')  # No relative motion, no collision
            diskA.velocity = V_rel
            diskB.velocity = np.zeros(2) # make sure it's exactly zero
        
        # diskB is stationary
        A = diskA.center
        V = diskA.velocity
        trajectory_line_diskA = np.array([-V[1], V[0], V[1]*A[0] - V[0]*A[1]])

        circumference_diskB = (diskB.center[0], diskB.center[1], (diskA.radius + diskB.radius))
        intersection_points = self.intersect_line_circle(trajectory_line_diskA, circumference_diskB)
        if not intersection_points:
            return float('inf')  # No intersection, no collision
        # Choose the intersection point closest to A
        B = min(intersection_points, key=lambda P: np.linalg.norm(np.array(P) - A))
        try:
            t = self.travel_with_friction(A, B, V, self.mu, self.g)
            if isinstance(t, tuple) or t <= self.eps_tol:
                return float('inf') # stops before reaching the other disk
            return t
        except:
            B_prime, t = self.travel_with_friction_no_solution(A, B, V, self.mu, self.g)
            return float('inf')

    # function to resolve collisions
    def resolve_collisions(self, collisions, disks, wall_lines):
        """
        This function resolves all collisions that occur at the same time.
        It updates the velocities of the disks involved in the collisions.
        Keep in mind that the disks are already updated to the time of collision.
        """
        # here the masses of the disks finally come into play
        
        # \begin{align*}
        # v_{1f} &= \left( \frac{m_1 - m_2}{m_1 + m_2} \right) v_{1i} + \left( \frac{2m_2}{m_1 + m_2} \right) v_{2i} \\
        # v_{2f} &= \left( \frac{2m_1}{m_1 + m_2} \right) v_{1i} + \left( \frac{m_2 - m_1}{m_1 + m_2} \right) v_{2i}
        # \end{align*}
        # 1D elastic collisions
        
        print("Resolving collisions...")

        # find the minimum collision time
        min_time = min(collision['time'] for collision in collisions)
        print(f"Minimum collision time: {min_time}")

        # take the elements involved in the collisions
        elements_involved = [collision['elements'] for collision in collisions if abs(collision['time'] - min_time) < self.eps_tol]
        assert len(elements_involved) > 0, "No collisions to resolve"
        assert all(len(e) == 2 for e in elements_involved), "Each collision must involve exactly two elements"
        print(f"Elements involved in collisions at time {min_time}: {elements_involved}")

        elem1, elem2 = list(elements_involved[0])

        assert isinstance(elem1, Disk) or isinstance(elem2, Disk), "At least one element must be a disk"

        if isinstance(elem1, Disk) and isinstance(elem2, Disk):
            # disk-disk collision
            diskA, diskB = elem1, elem2
            print(f"Disk-Disk collision between disks at {diskA.center} and {diskB.center}")
            # Compute the normal vector at the point of contact
            normal = diskB.center - diskA.center
            normal /= np.linalg.norm(normal)
            tangent = np.array([-normal[1], normal[0]])

            # Decompose velocities into normal and tangential components
            vA_n = np.dot(diskA.velocity, normal)
            vA_t = np.dot(diskA.velocity, tangent)
            vB_n = np.dot(diskB.velocity, normal)
            vB_t = np.dot(diskB.velocity, tangent)

            # Compute new normal velocities using 1D elastic collision equations
            mA, mB = diskA.mass, diskB.mass
            diskA.velocity = ( (mA - mB) / (mA + mB) ) * vA_n * normal + ( (2 * mB) / (mA + mB) ) * vB_n * normal + vA_t * tangent
            diskB.velocity = ( (2 * mA) / (mA + mB) ) * vA_n * normal + ( (mB - mA) / (mA + mB) ) * vB_n * normal + vB_t * tangent
            print(f"Updated velocities: DiskA {diskA.velocity}, DiskB {diskB.velocity}")
            return
        elif isinstance(elem1, Disk) and isinstance(elem2, str):
            # disk-wall collision
            disk, wall_key = elem1, elem2
        elif isinstance(elem2, Disk) and isinstance(elem1, str):
            # wall-disk collision
            disk, wall_key = elem2, elem1
        else:
            raise ValueError("Invalid elements in collision")
        
        print(f"Disk-Wall collision between disk at {disk.center} and wall '{wall_key}'")
        wall_line = wall_lines[wall_key]
        a, b, c = wall_line
        normal = np.array([b, a])
        normal /= np.linalg.norm(normal)
        tangent = np.array([-normal[1], normal[0]])
        v_n = np.dot(disk.velocity, normal)
        v_t = np.dot(disk.velocity, tangent)
        disk.velocity = v_n * normal - v_t * tangent
        print(f"Updated velocity of disk: {disk.velocity}")

        return

class Table():
    """
    A class representing a rectangular billiard table with disks and walls.
    """
    def __init__(self, 
                 width=10.0, 
                 height=5.0,
                 max_velocity=5.0,
                 eps_tolerance=1e-10):
        self.width = width
        self.height = height
        self.left = -width / 2
        self.right = width / 2
        self.bottom = -height / 2
        self.top = height / 2
        self.disks = []
        self.eps_tolerance = eps_tolerance
        self.max_velocity = max_velocity

        # a line is an array [a, b, c] representing ax + by + c = 0
        self.wall_lines = {
            'top': np.array([0, 1, -self.top]),
            'bottom': np.array([0, 1, -self.bottom]),
            'left': np.array([1, 0, -self.left]),
            'right': np.array([1, 0, -self.right])
        }

        # Initialize the collision engine
        self.collision_engine = CollisionEngine()

    def add_disk(self, disk):
        self.disks.append(disk)
    
    def stationary_status(self):
        for disk in self.disks:
            if disk.velocity_norm() > self.eps_tolerance:
                return False
        return True
    
    def system_energy(self):
        total_energy = 0.0
        for disk in self.disks:
            v = disk.velocity_norm()
            total_energy += 0.5 * disk.mass * v * v
        return total_energy

    def kick_disk(self, disk_index, power, angle):
        if disk_index < 0 or disk_index >= len(self.disks):
            raise IndexError("Disk index out of range.")
        assert power >= 0, "Power must be non-negative."
        assert power <= 1, "Power must be at most 1."
        assert 0 <= angle < 360, "Angle must be in [0, 360)."

        angle_rad = np.radians(angle)
        self.disks[disk_index].velocity += self.max_velocity * power * np.array([np.cos(angle_rad), np.sin(angle_rad)])
        self.evolve()

    def compute_collisions(self):
        """
        Compute all collisions for the current state of the system.
        """
        collisions = []
        """
        Structure of collisions:
        [
            { 
                "time": collision_time,         # this can also be np.inf if no collision
                "elements": set(diskA, diskB)   # or set(diskA, line_key)
            }
        ]
        """

        for diskA in self.disks:
            # check if disk has an initial velocity
            if diskA.velocity_norm() < self.eps_tolerance:
                diskA.velocity = np.zeros(2) # make sure it's exactly zero
                continue

            # the next two for loops could be done independently and in parallel
            # actually, to do the disk-disk collisions in parallel, we should first 
            # precompute all disk-disk combination and then cycle over them

            # disk-wall collisions
            for line_key, line_value in self.wall_lines.items():
                collisions.append({
                    'elements': {diskA, line_key},
                    'time': self.collision_engine.collision_disk_line(diskA, line_value)
                })

            # disk-disk collisions
            for diskB in self.disks:
                if diskB is diskA:
                    continue

                # Check if the combination of diskA and diskB is already in the list of collisions
                # this check we can safely avoid it if we cycle through combinations
                if any(diskA in collision['elements'] and diskB in collision['elements'] for collision in collisions):
                    continue
                
                collisions.append({
                    'elements': {diskA, diskB},
                    'time': self.collision_engine.collision_disk_disk(diskA, diskB)
                })

        return collisions

    # functions for evolving the system
    def particle_position(self, P0, v0, t, mu, g):
        """
        Compute the final position and velocity of a particle on a 2D plane subject to kinetic friction.

        Parameters
        ----------
        P0 : tuple (x0, y0)
            Initial position of the particle.
        v0 : tuple (vx0, vy0)
            Initial velocity vector.
        t : float
            Time elapsed.
        mu : float
            Coefficient of kinetic friction.
        g : float
            Gravitational acceleration.

        Returns
        -------
        (x, y, vx, vy) : tuple
            Final position (x,y) and final velocity components (vx, vy) at time t.
        """
        x0, y0 = P0
        vx0, vy0 = v0

        v0_mag = np.hypot(vx0, vy0)  # initial speed magnitude

        # If no initial speed -> stays in place with zero velocity
        if v0_mag == 0:
            return (x0, y0, 0.0, 0.0)

        a = mu * g  # deceleration magnitude (always >= 0)

        # Handle zero friction (a == 0): constant velocity motion
        if a == 0:
            # displacement = v0 * t, velocity unchanged
            x = x0 + vx0 * t
            y = y0 + vy0 * t
            return (x, y, vx0, vy0)

        # time to stop under constant deceleration a
        t_stop = v0_mag / a

        # distance traveled along initial direction
        if t <= t_stop:
            s = v0_mag * t - 0.5 * a * t**2
            speed = v0_mag - a * t
        else:
            # particle already stopped before time t
            s = v0_mag**2 / (2 * a)
            speed = 0.0

        # numeric safety: clamp tiny negative speeds to 0
        if speed < 1e-12:
            speed = 0.0

        # unit vector along initial velocity
        direction = np.array([vx0, vy0], dtype=float) / v0_mag
        displacement = s * direction
        x = x0 + displacement[0]
        y = y0 + displacement[1]

        # final velocity vector (along same direction while moving, zero when stopped)
        vx_final = direction[0] * speed
        vy_final = direction[1] * speed

        return (x, y, vx_final, vy_final)

    def advance_system_dt(self, dt):
        """
        Advance the system by a time step dt as if there were no obstacles.
        This function should be called after determining the next collision time,
        so that dt is the time until the next collision.
        """
        for disk in self.disks:
            if disk.velocity_norm() < self.eps_tolerance:
                disk.velocity = np.zeros(2) # make sure it's exactly zero
                continue
            x, y, vx, vy = self.particle_position(disk.center, disk.velocity, dt, self.collision_engine.mu, self.collision_engine.g)
            new_position = (x, y)
            new_velocity = (vx, vy)
            disk.center = np.array(new_position)
            disk.velocity = np.array(new_velocity)

    def evolve(self):
        """
        Evolve the system: 
        1. Compute all collisions
        2. Find the earliest collision
        3. Update positions of all disks to the time of collision
        4. Resolve the collision(s)
        5. Repeat until all disks are stationary
        """
        
        energy = []
        energy.append(self.system_energy())
        print(f"Initial system energy: {energy[-1]}")

        self.plot()

        while not self.stationary_status():
            
            # Compute all collisions
            collisions = self.compute_collisions()

            # Find the minimum collision time
            min_time = min(collision['time'] for collision in collisions)

            if min_time == float('inf'):
                # No more collisions will occur, evolve the system until all disks stop
                self.advance_system_dt(1000.0)  # arbitrary large time to ensure all disks stop
                # raise RuntimeError("No finite collision times detected, not implemented to evolve indefinitely yet.")
                break

            # Advance the system by the minimum collision time (modifies self.disks in place !!)
            self.advance_system_dt(min_time)

            self.plot()

            # Resolve all collisions that occur at min_time (modifies self.disks in place !!)
            self.collision_engine.resolve_collisions(collisions, self.disks, self.wall_lines)

            self.plot()

            energy.append(self.system_energy())
            print(f"System energy: {energy[-1]}")
        
        print("All disks are stationary now.")

    def plot(self):
        """
        Plot the current state of the table and disks.
        """
        
        fig, ax = plt.subplots()

        # Draw table
        table_rect = Rectangle((self.left, self.bottom), self.width, self.height, linewidth=1, edgecolor='black', facecolor='green')
        ax.add_patch(table_rect)

        # Draw disks with distinct colors and label them with their index
        cmap = plt.get_cmap('tab20')
        for i, disk in enumerate(self.disks):
            color = cmap(i % cmap.N)
            circle = Circle(disk.center, disk.radius, facecolor=color, edgecolor='black', alpha=0.8)
            ax.add_patch(circle)
            # Draw ID number at the center of the disk
            ax.text(disk.center[0], disk.center[1], str(i), ha='center', va='center',
                    color='white', fontsize=9, fontweight='bold')
            # Draw velocity vector
            ax.arrow(disk.center[0], disk.center[1], disk.velocity[0], disk.velocity[1],
                    head_width=0.1, head_length=0.1, fc='red', ec='red')

        ax.set_xlim(self.left - 0.1, self.right + 0.1)
        ax.set_ylim(self.bottom - 0.1, self.top + 0.1)
        ax.set_aspect('equal', adjustable='box')

        # plt.show(block=False)
        plt.pause(2)  # Pause to allow the plot to update
        plt.clf()  # Clear the figure for the next plot
        plt.close()

def game_1():
    """
    Ok, this works fine.
    """
    table = Table(width=10.0, height=5.0)
    # disk1 = Disk(radius=0.2, position=(-2.0, 0.0), velocity=(5.0, 0.0), mass=1.0)
    # disk2 = Disk(radius=0.2, position=(2.0, 0.0), velocity=(0.0, 0.0), mass=1.0)
    disk1 = Disk(radius=0.2, position=(-1.0, 0.0), velocity=(0.0, 0.0), mass=1.0)
    disk2 = Disk(radius=0.2, position=(2.0, 0.0), velocity=(-3.0/np.sqrt(2.0), 3.0/np.sqrt(2.0)), mass=1.0)
    disk3 = Disk(radius=0.2, position=(0.0, 0.0), velocity=(0.0, 0.5), mass=1.0)
    table.add_disk(disk1)
    table.add_disk(disk2)
    table.add_disk(disk3)

    table.plot()
    # kick the first disk
    table.kick_disk(0, power=1, angle=45)

    table.plot()

    table.kick_disk(0, power=1, angle=150)

    table.plot()

    table.kick_disk(1, power=1, angle=135)

    table.plot()


def game_2():
    """
    Problem for this case. What is going on?? numerical instability??
    """
    table = Table(width=10.0, height=5.0)
    disk1 = Disk(radius=0.2, position=(-1.0, 0.0), velocity=(3.5355339059327378, 3.0355339059327373), mass=1.0)
    disk2 = Disk(radius=0.2, position=(0.0, 1.0), velocity=(0.0, 0.5), mass=1.0)
    table.add_disk(disk1)
    table.add_disk(disk2)
    table.plot()
    table.kick_disk(0, power=0, angle=0)
    table.plot()

if __name__ == "__main__":
    game_2()

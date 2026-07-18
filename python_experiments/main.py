import numpy as np
from typing import List, Tuple, Union
import matplotlib.pyplot as plt
# from matplotlib.patches import Circle, Rectangle
import matplotlib.patches as patches

import numpy as np

# npDef = np.longdouble
npDef = np.float64
npDef_linalg = np.float64
epsTol = npDef(1e-12)

# helper functions for numpy arrays with default dtype npDef
def npArray(*args, **kwargs):
    return np.array(*args, dtype=npDef, **kwargs)

def npZeros(*args, **kwargs):
    return np.zeros(*args, dtype=npDef, **kwargs)

class Disk():
    def __init__(self, 
                 radius: npDef = npDef(1.0),
                 position: Tuple[npDef, npDef] = (npDef(0.0), npDef(0.0)),
                 velocity: Tuple[npDef, npDef] = (npDef(0.0), npDef(0.0)),
                 mass: npDef = npDef(1.0)):
        self.radius = radius
        self.center = npArray(position)
        self.velocity = npArray(velocity)
        self.mass = mass

    def velocity_norm(self) -> npDef:
        return np.linalg.norm(self.velocity)

class CollisionEngine():
    """
    A class to handle collision detection and response between disks and walls.
    """
    def __init__(self,
                 friction_coefficient: npDef = npDef(0.1),
                 gravity_acceleration: npDef = npDef(9.80665),
                 eps_tolerance: npDef = epsTol):
        self.mu = friction_coefficient
        self.g = gravity_acceleration
        self.eps_tol = eps_tolerance

    # functions for collision wall - disk
    def circle_centers_tangent_to_wall_on_line(
        self,
        wall_line: np.ndarray = npArray([]),
        constraint_line: np.ndarray = npArray([]),
        r: npDef = npDef(1.0),
        tol: npDef = epsTol
    ) -> List[Tuple[npDef, npDef]]:
        """
        Return list of (x_c, y_c) centers of circle(s) of radius r that are
        tangent to line W: a_w x + b_w y + c_w = 0 and whose center lies on
        line t: a_t x + b_t y + c_t = 0.

        The result can have 0, 1 or 2 points. Raises ValueError for degenerate inputs.
        """
        a_w, b_w, c_w = wall_line
        a_t, b_t, c_t = constraint_line

        # sanity
        if r < npDef(0.0):
            raise ValueError("radius must be non-negative")
        if np.abs(a_w) < tol and np.abs(b_w) < tol:
            raise ValueError("wall line W is invalid (a_w and b_w both zero)")
        if np.abs(a_t) < tol and np.abs(b_t) < tol:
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
            shifted_line = npArray([a_w, b_w, c_w - sign * target_distance])
            
            # Find intersection between constraint_line and shifted_line
            # Solve the system:
            # a_t*x + b_t*y + c_t = 0
            # a_w*x + b_w*y + (c_w - sign*target_distance) = 0
            
            # Matrix form: [[a_t, b_t], [a_w, b_w]] * [x, y]^T = [-c_t, -(c_w - sign*target_distance)]^T
            A = npArray([[a_t, b_t], [a_w, b_w]])
            b = npArray([-c_t, -(c_w - sign * target_distance)])

            try:
                # Check if the system is solvable
                det = a_t * b_w - a_w * b_t
                if np.abs(det) < tol:
                    # Lines are parallel or coincident
                    continue
                
                # solution = np.linalg.solve(A.astype(npDef_linalg), b.astype(npDef_linalg)).astype(npDef)
                # x, y = solution[0], solution[1]
                # solve the 2x2 system manually to avoid precision issues
                a_, b_, c_, d_ = A.flatten()
                det = a_*d_ - b_*c_
                e_, f_ = b
                det = a_ * d_ - b_ * c_
                if det == 0:
                    raise ValueError("Matrix is singular")
                x = (e_ * d_ - b_ * f_) / det
                y = (a_ * f_ - e_ * c_) / det
                
                # Verify the solution satisfies both equations (accounting for floating point errors)
                if (np.abs(a_t*x + b_t*y + c_t) < tol and 
                    np.abs(a_w*x + b_w*y + c_w - sign * target_distance) < tol):
                    solutions.append((x, y))
                    
            except np.linalg.LinAlgError:
                continue
        
        # Remove duplicates (can happen when lines are exactly r distance apart in certain configurations)
        unique_solutions = []
        for sol in solutions:
            is_duplicate = False
            for existing in unique_solutions:
                if np.linalg.norm(npArray(sol) - npArray(existing)) < tol:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_solutions.append(sol)
        
        return unique_solutions

    def travel_with_friction(
            self, 
            A: Tuple[npDef,npDef],
            B: Tuple[npDef,npDef],
            v: Tuple[npDef,npDef],
            mu: npDef,
            g: npDef
        ) -> Union[npDef, Tuple[Tuple[npDef,npDef], npDef]]:
        """
        A=(xA,yA), B=(xB,yB), v=(vx,vy). Returns:
        - time (float) if reaches B, or
        - ((xB',yB'), time_to_stop) if it stops before B.
        """
        xA,yA = A; xB,yB = B; vx,vy = v
        dx,dy = xB-xA, yB-yA
        v0 = np.sqrt(vx*vx + vy*vy)
        if v0 == npDef(0.0):
            return npDef(0.0) if dx==npDef(0.0) and dy==npDef(0.0) else ((xA,yA), npDef(0.0))
        ux,uy = vx/v0, vy/v0
        s_target = dx*ux + dy*uy            # signed distance along velocity direction
        if s_target <= 0:                    # B is at or behind A in motion direction
            return np.inf if s_target < npDef(0.0) else npDef(0.0)
        a = mu * g
        if a <= npDef(0.0):                           # no deceleration, reaching B is guaranteed
            return s_target / v0
        disc = v0*v0 - npDef(2.0)*a*s_target
        if disc >= npDef(0.0):                        # can reach B
            return (v0 - np.sqrt(disc)) / a
        # cannot reach B: compute stopping point and time to stop
        s_stop = v0*v0 / (npDef(2.0)*a)
        t_stop = v0 / a
        x_stop = xA + ux * s_stop
        y_stop = yA + uy * s_stop
        return ((x_stop, y_stop), t_stop)

    def collision_disk_line(self, 
                            disk: Disk,
                            line: np.ndarray) -> npDef:
        """
        This function computes the length and the time of collision for
         a disk with a given trajectory and a given line, which is the 
         line of a wall.
        """
        A = disk.center
        V = disk.velocity
        # compute the line parallel to V that passes through A
        trajectory_line = npArray([-V[1], V[0], V[1]*A[0] - V[0]*A[1]])
        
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
            return np.inf # no intersection, no collision
        
        try:
            t = self.travel_with_friction(A, B, V, self.mu, self.g)
            # check if t is a float or a tuple
            if isinstance(t, tuple) or t <= self.eps_tol:
                return np.inf # stops before reaching the wall
            return t
        except:
            B_prime, t = self.travel_with_friction(A, B, V, self.mu, self.g)
            return np.inf

    # # functions for disk-disk collisions
    # def generate_collision_polynomial_coefficients(self):
    #     """
    #     Generates a python function that returns polynomial coefficients 
    #     for the collision equation.
    #     """
    #     # 1. Define Symbols
    #     t = sp.symbols('t', real=True)
    #     xA, yA, xB, yB = sp.symbols('xA yA xB yB', real=True)
    #     vAx, vAy, vBx, vBy = sp.symbols('vAx vAy vBx vBy', real=True)
    #     rA, rB = sp.symbols('rA rB', real=True, positive=True)
    #     a = sp.symbols('a', real=True, positive=True)

    #     # 2. Robust Acceleration (Piecewise prevents divide-by-zero)
    #     vA_sq = vAx**2 + vAy**2
    #     vB_sq = vBx**2 + vBy**2
    #     vA_mag = sp.sqrt(vA_sq)
    #     vB_mag = sp.sqrt(vB_sq)

    #     # If velocity is 0, acceleration is 0. Else a = -a * (v/|v|)
    #     aAx = sp.Piecewise((0, sp.Eq(vA_sq, 0)), (-a * vAx / vA_mag, True))
    #     aAy = sp.Piecewise((0, sp.Eq(vA_sq, 0)), (-a * vAy / vA_mag, True))
    #     aBx = sp.Piecewise((0, sp.Eq(vB_sq, 0)), (-a * vBx / vB_mag, True))
    #     aBy = sp.Piecewise((0, sp.Eq(vB_sq, 0)), (-a * vBy / vB_mag, True))

    #     # 3. Position Equations
    #     pAx = xA + vAx*t + 0.5*aAx*t**2
    #     pAy = yA + vAy*t + 0.5*aAy*t**2
    #     pBx = xB + vBx*t + 0.5*aBx*t**2
    #     pBy = yB + vBy*t + 0.5*aBy*t**2

    #     # 4. Collision Equation: dist^2 - (rA+rB)^2 = 0
    #     collision_eq = (pAx - pBx)**2 + (pAy - pBy)**2 - (rA + rB)**2

    #     # 5. Extract Coefficients for the quartic polynomial: c0*t^4 + ... + c4 = 0
    #     # We use .as_poly(t) to ensure we get coefficients in order of decreasing power
    #     poly = sp.Poly(collision_eq, t)
    #     coeffs = poly.all_coeffs()

    #     # 6. Create a fast numerical function (lambdify)
    #     # This converts SymPy math to NumPy math for speed
    #     args = (xA, yA, xB, yB, vAx, vAy, vBx, vBy, rA, rB, a)
    #     get_coeffs_func = sp.lambdify(args, coeffs, modules='numpy')

    #     return get_coeffs_func

    # def collision_disk_disk(
    #     self,
    #     diskA: Disk,
    #     diskB: Disk
    # ) -> npDef:
    #     xA, yA = diskA.center
    #     xB, yB = diskB.center
    #     rA = diskA.radius
    #     rB = diskB.radius
    #     vAx, vAy = diskA.velocity
    #     vBx, vBy = diskB.velocity
    #     a = self.mu * self.g
        
    #     state = {
    #         'xA': xA, 'yA': yA,
    #         'vAx': vAx, 'vAy': vAy,
    #         'xB': xB, 'yB': yB,
    #         'vBx': vBx, 'vBy': vBy
    #     }
    #     friction_a = a

    #     current_time = 0.0
        
    #     # We allow up to 2 "phases" (Phase 1: both move, Phase 2: one moves). 
    #     # If both stop, the loop ends.
    #     max_iterations = 3 
        
    #     # Extract mutable variables
    #     s = state.copy()
        
    #     for _ in range(max_iterations):
    #         # --- A. Calculate Stop Times ---
    #         vA_mag = np.sqrt(s['vAx']**2 + s['vAy']**2)
    #         vB_mag = np.sqrt(s['vBx']**2 + s['vBy']**2)
            
    #         # Avoid division by zero if already stopped
    #         t_stop_A = vA_mag / friction_a if vA_mag > 1e-9 else 0.0
    #         t_stop_B = vB_mag / friction_a if vB_mag > 1e-9 else 0.0
            
    #         # If both are stopped, no collision is possible (assuming they aren't overlapping already)
    #         if t_stop_A == 0 and t_stop_B == 0:
    #             return np.inf

    #         # Determine the time window for this phase
    #         # The physics are valid only until the *first* object stops
    #         active_times = [t for t in [t_stop_A, t_stop_B] if t > 1e-9]
    #         max_valid_t = min(active_times) if active_times else 0.0
            
    #         # --- B. Solve Polynomial for this Window ---
    #         get_poly_coeffs = self.generate_collision_polynomial_coefficients()  # this we should do it once for speed
    #         coeffs = get_poly_coeffs(
    #             s['xA'], s['yA'], s['xB'], s['yB'],
    #             s['vAx'], s['vAy'], s['vBx'], s['vBy'],
    #             rA, rB, friction_a
    #         )
            
    #         # NumPy roots finds all complex roots of the polynomial
    #         roots = np.roots(coeffs)
            
    #         # Filter for real, positive roots within the valid time window
    #         valid_roots = []
    #         for r in roots:
    #             if np.isreal(r):
    #                 r_real = r.real
    #                 # We use a small epsilon for 0 to handle floating point noise
    #                 if -1e-9 <= r_real <= max_valid_t + 1e-9:
    #                     valid_roots.append(max(0.0, r_real))
            
    #         # remove from valid roots any roots that are smaller than self.eps_tol
    #         valid_roots = [r for r in valid_roots if r > self.eps_tol]

    #         if valid_roots:
    #             # Found a collision in this phase!
    #             return current_time + min(valid_roots)
            
    #         # --- C. Advance Simulation to Next Phase ---
    #         # If no collision, advance the system to the moment the first disk stops
    #         dt = max_valid_t
    #         current_time += dt
            
    #         # Update positions
    #         # x_new = x + vt - 0.5 * a * (v/|v|) * t^2
    #         # Note: We must update BOTH disks to the time 'dt'
    #         for disk in ['A', 'B']:
    #             vx, vy = s[f'v{disk}x'], s[f'v{disk}y']
    #             v_mag = np.sqrt(vx**2 + vy**2)
                
    #             if v_mag > 1e-9:
    #                 ax = -friction_a * vx / v_mag
    #                 ay = -friction_a * vy / v_mag
                    
    #                 # Update pos
    #                 s[f'x{disk}'] += vx*dt + 0.5*ax*dt**2
    #                 s[f'y{disk}'] += vy*dt + 0.5*ay*dt**2
                    
    #                 # Update vel (clamp to 0 if it was the one stopping)
    #                 # If this disk is the one that reached t_stop, set vel to 0
    #                 t_stop = t_stop_A if disk == 'A' else t_stop_B
    #                 if abs(t_stop - dt) < 1e-7:
    #                     s[f'v{disk}x'] = 0.0
    #                     s[f'v{disk}y'] = 0.0
    #                 else:
    #                     s[f'v{disk}x'] += ax*dt
    #                     s[f'v{disk}y'] += ay*dt
    #             else:
    #                 # Disk was already static, just stays there
    #                 pass

    #     return np.inf # No collision after checking all phases

    @staticmethod
    def _get_collision_coeffs_fast(x0A, y0A, vxA, vyA, axA, ayA, x0B, y0B, vxB, vyB, axB, ayB, rA, rB):
        x0 = 1.0*axA
        x1 = 1.0*axB
        x2 = 1.0*ayA
        x3 = 1.0*ayB
        x4 = 2.0*vxA
        x5 = 2.0*vyA
        x6 = 2.0*vxB
        x7 = 2.0*vyB
        return [
            0.25*axA**2 - 0.5*axA*axB + 0.25*axB**2 + 0.25*ayA**2 - 0.5*ayA*ayB + 0.25*ayB**2,
            vxA*x0 - vxA*x1 - vxB*x0 + vxB*x1 + vyA*x2 - vyA*x3 - vyB*x2 + vyB*x3,
            1.0*vxA**2 + 1.0*vxB**2 - vxB*x4 + 1.0*vyA**2 + 1.0*vyB**2 - vyB*x5 + x0*x0A - x0*x0B - x0A*x1 + x0B*x1 + x2*y0A - x2*y0B - x3*y0A + x3*y0B,
            x0A*x4 - x0A*x6 - x0B*x4 + x0B*x6 + x5*y0A - x5*y0B - x7*y0A + x7*y0B,
            -1.0*rA**2 - 2.0*rA*rB - 1.0*rB**2 + 1.0*x0A**2 - 2.0*x0A*x0B + 1.0*x0B**2 + 1.0*y0A**2 - 2.0*y0A*y0B + 1.0*y0B**2,
        ]
    
    def collision_disk_disk(
        self,
        diskA: Disk,
        diskB: Disk
    ) -> npDef:
        xA, yA = diskA.center
        xB, yB = diskB.center
        rA = diskA.radius
        rB = diskB.radius
        vAx, vAy = diskA.velocity
        vBx, vBy = diskB.velocity
        a = self.mu * self.g
        
        state = {
            'xA': xA, 'yA': yA,
            'vAx': vAx, 'vAy': vAy,
            'xB': xB, 'yB': yB,
            'vBx': vBx, 'vBy': vBy
        }
        friction_a = a

        current_time = 0.0
        
        # We allow up to 2 "phases" (Phase 1: both move, Phase 2: one moves). 
        # If both stop, the loop ends.
        max_iterations = 3 
        
        # Extract mutable variables
        s = state.copy()
        
        for _ in range(max_iterations):
            # --- A. Calculate Stop Times ---
            vA_mag = np.sqrt(s['vAx']**2 + s['vAy']**2)
            vB_mag = np.sqrt(s['vBx']**2 + s['vBy']**2)
            
            # Avoid division by zero if already stopped
            t_stop_A = vA_mag / friction_a if vA_mag > 1e-9 else 0.0
            t_stop_B = vB_mag / friction_a if vB_mag > 1e-9 else 0.0
            
            # If both are stopped, no collision is possible (assuming they aren't overlapping already)
            if t_stop_A == 0 and t_stop_B == 0:
                return np.inf

            # Determine the time window for this phase
            # The physics are valid only until the *first* object stops
            active_times = [t for t in [t_stop_A, t_stop_B] if t > 1e-9]
            max_valid_t = min(active_times) if active_times else 0.0
            
            # --- B. Solve Polynomial for this Window ---
            
            # 1. Calculate Acceleration Components for this phase
            # (We do this numerically here, avoiding symbolic Piecewise logic)
            if vA_mag > 1e-9:
                axA = -friction_a * s['vAx'] / vA_mag
                ayA = -friction_a * s['vAy'] / vA_mag
            else:
                axA, ayA = 0.0, 0.0

            if vB_mag > 1e-9:
                axB = -friction_a * s['vBx'] / vB_mag
                ayB = -friction_a * s['vBy'] / vB_mag
            else:
                axB, ayB = 0.0, 0.0

            # 2. Call the pre-compiled, optimized function
            coeffs = self._get_collision_coeffs_fast(
                s['xA'], s['yA'], s['vAx'], s['vAy'], axA, ayA,
                s['xB'], s['yB'], s['vBx'], s['vBy'], axB, ayB,
                rA, rB
            )

            # 3. Solve roots (Standard Numpy)
            roots = np.roots(coeffs)
            
            # Filter for real, positive roots within the valid time window
            valid_roots = []
            for r in roots:
                if np.isreal(r):
                    r_real = r.real
                    # We use a small epsilon for 0 to handle floating point noise
                    if -1e-9 <= r_real <= max_valid_t + 1e-9:
                        valid_roots.append(max(0.0, r_real))
            
            # remove from valid roots any roots that are smaller than self.eps_tol
            valid_roots = [r for r in valid_roots if r > self.eps_tol]

            if valid_roots:
                # Found a collision in this phase!
                return current_time + min(valid_roots)
            
            # --- C. Advance Simulation to Next Phase ---
            # If no collision, advance the system to the moment the first disk stops
            dt = max_valid_t
            current_time += dt
            
            # Update positions
            # x_new = x + vt - 0.5 * a * (v/|v|) * t^2
            # Note: We must update BOTH disks to the time 'dt'
            for disk in ['A', 'B']:
                vx, vy = s[f'v{disk}x'], s[f'v{disk}y']
                v_mag = np.sqrt(vx**2 + vy**2)
                
                if v_mag > 1e-9:
                    ax = -friction_a * vx / v_mag
                    ay = -friction_a * vy / v_mag
                    
                    # Update pos
                    s[f'x{disk}'] += vx*dt + 0.5*ax*dt**2
                    s[f'y{disk}'] += vy*dt + 0.5*ay*dt**2
                    
                    # Update vel (clamp to 0 if it was the one stopping)
                    # If this disk is the one that reached t_stop, set vel to 0
                    t_stop = t_stop_A if disk == 'A' else t_stop_B
                    if abs(t_stop - dt) < 1e-7:
                        s[f'v{disk}x'] = 0.0
                        s[f'v{disk}y'] = 0.0
                    else:
                        s[f'v{disk}x'] += ax*dt
                        s[f'v{disk}y'] += ay*dt
                else:
                    # Disk was already static, just stays there
                    pass

        return np.inf # No collision after checking all phases

    # function to resolve collisions
    def resolve_collisions(self, 
                           collisions: List[dict],
                           disks: List[Disk], 
                           wall_lines: List[str]) -> None:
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
        min_time = np.min(npArray([collision['time'] for collision in collisions]))
        print(f"Minimum collision time: {min_time}")

        # take the elements involved in the collisions
        elements_involved = [collision['elements'] for collision in collisions if np.abs(collision['time'] - min_time) < self.eps_tol]
        assert len(elements_involved) > npDef(0.0), "No collisions to resolve"
        assert all(len(e) == 2 for e in elements_involved), "Each collision must involve exactly two elements"
        print(f"Elements involved in collisions at time {min_time}: {elements_involved}")

        # elem1, elem2 = list(elements_involved[0])
        for elem_pair in elements_involved:
            elem1, elem2 = elem_pair

            assert isinstance(elem1, Disk) or isinstance(elem2, Disk), "At least one element must be a disk"

            if isinstance(elem1, Disk) and isinstance(elem2, Disk):
                # disk-disk collision
                diskA, diskB = elem1, elem2
                print(f"Disk-Disk collision between disks at {diskA.center} and {diskB.center}")
                # Compute the normal vector at the point of contact
                normal = diskB.center - diskA.center
                normal /= np.linalg.norm(normal)
                tangent = npArray([-normal[1], normal[0]])

                # Decompose velocities into normal and tangential components
                vA_n = np.dot(diskA.velocity, normal)
                vA_t = np.dot(diskA.velocity, tangent)
                vB_n = np.dot(diskB.velocity, normal)
                vB_t = np.dot(diskB.velocity, tangent)

                # Compute new normal velocities using 1D elastic collision equations
                mA, mB = diskA.mass, diskB.mass
                diskA.velocity = ( (mA - mB) / (mA + mB) ) * vA_n * normal + ( (npDef(2.0) * mB) / (mA + mB) ) * vB_n * normal + vA_t * tangent
                diskB.velocity = ( (npDef(2.0) * mA) / (mA + mB) ) * vA_n * normal + ( (mB - mA) / (mA + mB) ) * vB_n * normal + vB_t * tangent
                print(f"Updated velocities: DiskA {diskA.velocity}, DiskB {diskB.velocity}")
                # return
                continue    # proceed to next collision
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
            normal = npArray([b, a])
            normal /= np.linalg.norm(normal)
            tangent = npArray([-normal[1], normal[0]])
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
                 width: npDef = npDef(10.0),
                 height: npDef = npDef(5.0),
                 max_velocity: npDef = npDef(5.0),
                 eps_tolerance: npDef = epsTol):
        self.width = width
        self.height = height
        self.left = -width / npDef(2.0)
        self.right = width / npDef(2.0)
        self.bottom = -height / npDef(2.0)
        self.top = height / npDef(2.0)
        self.disks = []
        self.eps_tolerance = eps_tolerance
        self.max_velocity = max_velocity

        # a line is an array [a, b, c] representing ax + by + c = 0
        self.wall_lines = {
            'top': npArray([0, 1, -self.top]),
            'bottom': npArray([0, 1, -self.bottom]),
            'left': npArray([1, 0, -self.left]),
            'right': npArray([1, 0, -self.right])
        }

        # Initialize the collision engine
        self.collision_engine = CollisionEngine()

    def add_disk(self, 
                 disk: Disk) -> None:
        self.disks.append(disk)

    def stationary_status(self) -> bool:
        for disk in self.disks:
            if disk.velocity_norm() > self.eps_tolerance:
                return False
        return True

    def system_energy(self) -> npDef:
        total_energy = npDef(0.0)
        for disk in self.disks:
            v = disk.velocity_norm()
            total_energy += npDef(0.5) * disk.mass * v * v
        return total_energy

    def kick_disk(self, 
                  disk_index: int,
                  power: npDef,
                  angle: npDef) -> None:
        if disk_index < 0 or disk_index >= len(self.disks):
            raise IndexError("Disk index out of range.")
        assert power >= npDef(0.0), "Power must be non-negative."
        assert power <= npDef(1.0), "Power must be at most 1."
        assert npDef(0.0) <= angle < npDef(360.0), "Angle must be in [0, 360)."

        angle_rad = np.radians(angle)
        self.disks[disk_index].velocity += self.max_velocity * power * npArray([np.cos(angle_rad), np.sin(angle_rad)])
        self.evolve()

    def compute_collisions(self) -> List[dict]:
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
                diskA.velocity = npZeros(2) # make sure it's exactly zero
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
    def particle_position(self, 
                          P0: Tuple[npDef, npDef],
                          v0: Tuple[npDef, npDef], 
                          t: npDef,
                          mu: npDef, 
                          g: npDef) -> Tuple[npDef, npDef, npDef, npDef]:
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
        if v0_mag == npDef(0.0):
            return (x0, y0, npDef(0.0), npDef(0.0))

        a = mu * g  # deceleration magnitude (always >= 0)

        # Handle zero friction (a == 0): constant velocity motion
        if a == npDef(0.0):
            # displacement = v0 * t, velocity unchanged
            x = x0 + vx0 * t
            y = y0 + vy0 * t
            return (x, y, vx0, vy0)

        # time to stop under constant deceleration a
        t_stop = v0_mag / a

        # distance traveled along initial direction
        if t <= t_stop:
            s = v0_mag * t - npDef(0.5) * a * t**2
            speed = v0_mag - a * t
        else:
            # particle already stopped before time t
            s = v0_mag**2 / (npDef(2.0) * a)
            speed = npDef(0.0)

        # numeric safety: clamp tiny negative speeds to 0
        if speed < epsTol:
            speed = npDef(0.0)

        # unit vector along initial velocity
        direction = npArray([vx0, vy0]) / v0_mag
        displacement = s * direction
        x = x0 + displacement[0]
        y = y0 + displacement[1]

        # final velocity vector (along same direction while moving, zero when stopped)
        vx_final = direction[0] * speed
        vy_final = direction[1] * speed

        return (x, y, vx_final, vy_final)

    def advance_system_dt(self, 
                          dt: npDef) -> None:
        """
        Advance the system by a time step dt as if there were no obstacles.
        This function should be called after determining the next collision time,
        so that dt is the time until the next collision.
        """
        for disk in self.disks:
            if disk.velocity_norm() < self.eps_tolerance:
                disk.velocity = npZeros(2) # make sure it's exactly zero
                continue
            x, y, vx, vy = self.particle_position(disk.center, disk.velocity, dt, self.collision_engine.mu, self.collision_engine.g)
            new_position = (x, y)
            new_velocity = (vx, vy)
            disk.center = npArray(new_position)
            disk.velocity = npArray(new_velocity)

    def evolve(self) -> None:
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
            min_time = np.min(npArray([collision['time'] for collision in collisions]))

            if min_time == np.inf:
                # No more collisions will occur, evolve the system until all disks stop
                self.advance_system_dt(npDef(1000.0))  # arbitrary large time to ensure all disks stop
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
        return

    def plot(self, step_number: int = None) -> None:
        """
        Plot the current state of the table and disks.
        """
        
        # 1. Create figure and axis
        # We specify figsize to ensure consistent output size
        fig, ax = plt.subplots(figsize=(9, 6))

        # 2. Draw table
        table_rect = patches.Rectangle(
            (self.left, self.bottom), self.width, self.height, 
            linewidth=1, edgecolor='black', facecolor='green'
        )
        ax.add_patch(table_rect)

        # 3. Draw disks
        cmap = plt.get_cmap('tab20')
        for i, disk in enumerate(self.disks):
            color = cmap(i % cmap.N)
            circle = patches.Circle(
                disk.center, disk.radius, 
                facecolor=color, edgecolor='black', alpha=0.8
            )
            ax.add_patch(circle)

            # Draw ID number
            ax.text(
                disk.center[0], disk.center[1], str(i), 
                ha='center', va='center',
                color='white', fontsize=9, fontweight='bold'
            )

            # 4. Check Velocity Condition (New Feature)
            # Calculate speed (magnitude of velocity vector)
            speed = np.linalg.norm(disk.velocity) 
            
            # Only draw arrow if speed is greater than 1e-12
            if speed > 1e-12:
                ax.arrow(
                    disk.center[0], disk.center[1], 
                    disk.velocity[0]/10, disk.velocity[1]/10,
                    head_width=0.1, head_length=0.1, 
                    fc='red', ec='red'
                )

        # 5. Set axis limits and aspect ratio
        ax.set_xlim(self.left - 0.1, self.right + 0.1)
        ax.set_ylim(self.bottom - 0.1, self.top + 0.1)
        ax.set_aspect('equal', adjustable='box')

        # 6. File Saving Logic (Optimized)
        # Ideally, pass the simulation step number to the function to avoid checking files
        base_path = '/home/ematambu/Documents/elastic_collisions/python_experiments/'
        if step_number is not None:
            filename = f"table_state_{step_number:03d}.png"
        else:
            # Fallback: Find next available index (Warning: Slower over time)
            i = 0
            while os.path.exists(base_path + f"table_state_{i:03d}.png"):
                i += 1
            filename = f"table_state_{i:03d}.png"

        filename = base_path + filename 

        plt.savefig(filename, dpi=300) # Increased DPI for better quality
        
        # 7. CRITICAL: Close the specific figure to free memory
        plt.close(fig)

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
    Ok, this works fine.
    """
    table = Table(width=npDef(10.0), height=npDef(5.0))
    disk1 = Disk(radius=npDef(0.2), 
                 position=(npDef(-1.0), npDef(0.0)), 
                 velocity=(npDef(3.5355339059327378), npDef(3.0355339059327373)), 
                 mass=npDef(1.0))
    disk2 = Disk(radius=npDef(0.2), 
                 position=(npDef(0.0), npDef(1.0)), 
                 velocity=(npDef(0.0), npDef(0.5)), 
                 mass=npDef(1.0))
    table.add_disk(disk1)
    table.add_disk(disk2)
    
    table.plot()
    table.kick_disk(int(0),
                    power=npDef(0.0), 
                    angle=npDef(0.0))
    table.plot()

def game_3():
    """
    Ok, this works fine.
    Handles 2 collisions at the same time (disk-wall disk-wall).
    """
    table = Table(width=npDef(10.0), height=npDef(5.0))
    disk1 = Disk(
        radius=npDef(0.2), 
        position=(npDef(-1.0), npDef(0.05)), 
        velocity=(npDef(5.0), npDef(0.0)),
        mass=npDef(1.0)
    )
    disk2 = Disk(
        radius=npDef(0.2), 
        position=(npDef(1.0), npDef(-0.05)), 
        velocity=(npDef(-5.0), npDef(0.0)), 
        mass=npDef(1.0)
    )
    table.add_disk(disk1)
    table.add_disk(disk2)

    table.plot()

    table.kick_disk(int(0),
                    power=npDef(0.0), 
                    angle=npDef(0.0))
    table.plot()

def game_4():
    """
    Ok, this works fine.
    Test 2 collisions at the same time (disk-disk disk-disk).
    """
    table = Table(width=npDef(10.0), height=npDef(5.0))
    disk1 = Disk(
        radius=npDef(0.2), 
        position=(npDef(-1.0), npDef(0.0)), 
        velocity=(npDef(5.0), npDef(0.0)),
        mass=npDef(1.0)
    )
    disk2 = Disk(
        radius=npDef(0.2), 
        position=(npDef(1.0), npDef(0.0)), 
        velocity=(npDef(-5.0), npDef(0.0)), 
        mass=npDef(1.0)
    )
    table.add_disk(disk1)
    table.add_disk(disk2)

    disk3 = Disk(
        radius=npDef(0.2), 
        position=(npDef(1.0), npDef(1.0)),
        velocity=(npDef(-5.0), npDef(0.0)),
        mass=npDef(1.0)
    )
    disk4 = Disk(
        radius=npDef(0.2), 
        position=(npDef(-1.0), npDef(1.0)), 
        velocity=(npDef(5.0), npDef(0.0)),
        mass=npDef(1.0)
    )
    table.add_disk(disk3)
    table.add_disk(disk4)

    table.plot()

    table.kick_disk(int(0),
                    power=npDef(0.0), 
                    angle=npDef(0.0))
    table.plot()

def game_5():
    """
    Test a collision with 3 elements
    This is not physically correct !!!
    """
    table = Table(width=npDef(10.0), height=npDef(5.0))
    disk1 = Disk(
        radius=npDef(0.2), 
        position=(npDef(0.0), npDef(0.0)),
        velocity=(npDef(np.cos(np.pi/6)), npDef(np.sin(np.pi/6))),
        mass=npDef(1.0)
    )
    disk2 = Disk(
        radius=npDef(0.2), 
        position=(npDef(1.0), npDef(0.0)),
        velocity=(npDef(-np.cos(np.pi/6)), npDef(np.sin(np.pi/6))),
        mass=npDef(1.0)
    )
    disk3 = Disk(
        radius=npDef(0.2),
        position=(npDef(0.5), npDef(np.sqrt(3)/2)),
        velocity=(npDef(0.0), npDef(-1.0)),
        mass=npDef(1.0)
    )
    table.add_disk(disk1)
    table.add_disk(disk2)
    table.add_disk(disk3)
    table.plot()
    table.kick_disk(int(0),
                    power=npDef(0.0), 
                    angle=npDef(0.0))
    table.plot()

def game_6():
    """
    Test a scenario with a collision with three disks
    """
    table = Table(width=npDef(10.0), height=npDef(5.0))
    disk1 = Disk(
        radius=npDef(0.2), 
        position=(npDef(0.0), npDef(-1.0)),
        velocity=(npDef(0.0), npDef(5.0)),
        mass=npDef(1.0)
    )
    disk2 = Disk(
        radius=npDef(0.2), 
        position=(npDef(-0.3), npDef(0.0)),
        velocity=(npDef(0.0), npDef(0.0)),
        mass=npDef(1.0)
    )
    disk3 = Disk(
        radius=npDef(0.2),
        position=(npDef(0.3), npDef(0.0)),
        velocity=(npDef(0.0), npDef(0.0)),
        mass=npDef(1.0)
    )
    table.add_disk(disk1)
    table.add_disk(disk2)
    table.add_disk(disk3)
    table.plot()
    table.kick_disk(int(0),
                    power=npDef(0.0), 
                    angle=npDef(0.0))
    table.plot()

def game_7():
    """
    Stress simulation with many disks disposed on a regular grid.
    """
    table = Table(width=npDef(10.0), height=npDef(10.0))

    for i in [-4, -3, -2, -1, 0, 1, 2, 3, 4]:
        for j in [-4, -3, -2, -1, 0, 1, 2, 3, 4]:
            disk = Disk(
                radius=npDef(0.2), 
                position=(npDef(i), npDef(j)),
                velocity=(npDef(0.0), npDef(0.0)),
                mass=npDef(1.0)
            )
            table.add_disk(disk)

    table.plot()
    # assign some velocities to some disks
    max_velocity = npDef(20.0)
    angle = npDef(13.7)
    table.disks[0].velocity = npArray([max_velocity * np.cos(np.radians(angle)), max_velocity * np.sin(np.radians(angle))])
    # for i in [0, 5, 10, 15, 20, 25, 30, 35, 40]:
    #     table.disks[i].velocity = npArray([max_velocity * np.cos(np.radians(angle)), max_velocity * np.sin(np.radians(angle))])
    table.plot()
    table.kick_disk(0, power=0, angle=0)
    table.plot()

if __name__ == "__main__":
    # remove all png files in the current directory
    import os
    base_path = '/home/ematambu/Documents/elastic_collisions/python_experiments/'
    for file in os.listdir(base_path):
        if file.endswith('.png'):
            os.remove(os.path.join(base_path, file))
    
    # game_1() # ok
    # game_2() # ok
    # game_3() # ok
    # game_4() # ok
    # game_5()    # not physically correct, but ok...
    # game_6()    # not physically correct, but ok...
    game_7()    # stress test with many disks
#!/usr/bin/env python3
"""
Simplified Black Hole Magnetic Field Visualization Tool
Plots different magnetic field geometries around a black hole
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import NamedTuple


# ==================== PART 1: Magnetic Field Geometry Calculations ====================
# These functions calculate scalar potentials for different magnetic field configurations
# The scalar potential is like an electric potential, but for magnetic fields

SMALL = 1e-12


class FieldData(NamedTuple):
    potential: np.ndarray
    dA_dr: np.ndarray
    dA_dtheta: np.ndarray


def hemisphere_sign(values: np.ndarray) -> np.ndarray:
    """Return ±1 with a small bias to keep derivatives defined at the equator."""
    return np.where(values >= 0.0, 1.0, -1.0)

def radial_field(r, theta):
    """
    Radial field: radiates outward from the black hole center
    Formula: 1 - |cos(θ)| 
    Physics: Strongest at equator (θ=90°), weakest at poles
    """
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    potential = 1.0 - np.abs(cos_theta)
    dA_dr = np.zeros_like(r)
    dA_dtheta = sin_theta * hemisphere_sign(cos_theta)
    return FieldData(potential, dA_dr, dA_dtheta)


def vertical_field(r, theta):
    """
    Vertical field: parallel to the rotation axis
    Formula: r × sin(θ)
    Physics: Strength increases with distance and proximity to equator
    """
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    potential = r * sin_theta
    dA_dr = sin_theta
    dA_dtheta = r * cos_theta
    return FieldData(potential, dA_dr, dA_dtheta)


def dipole_field(r, theta):
    """
    Dipole field: like Earth's magnetic field with north and south poles
    Formula: Complex combination of radial and angular components
    Physics: Field lines emerge from one pole and curve to enter the other
    """
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    abs_cos = np.clip(np.abs(cos_theta), SMALL, 1.0)
    cos_sign = hemisphere_sign(cos_theta)
    
    mu = 4.0      # Concentration parameter
    nu = 0.75     # Radial decay parameter
    r0 = 4.0      # Characteristic radius
    
    Fm = 1.0 - np.power(abs_cos, mu)
    Fp = 1.0 + np.power(abs_cos, mu)
    lnFp = np.log(Fp)
    r_term = np.power(r + r0, nu)
    
    potential = 0.5 * (r_term * Fm + 2.0 * Fp * (1.0 - lnFp))
    
    dA_dr = (0.375*(1 - np.power(cos_theta,4)))/np.power(4 + r,0.25)
    
    dA_dtheta = np.power(cos_theta,3)*(2.*np.power(4 + r,0.75) + 
                  4.*np.log(1 + np.power(cos_theta,4)))*sin_theta
    
    return FieldData(potential, dA_dr, dA_dtheta)


def parabolic_field(r, theta, k=0.75):
    """
    Parabolic field: field lines form parabolic shapes
    Formula: r^k × (1 - |cos(θ)|)
    Physics: Combines radial growth with angular distribution
    """
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    radial_factor = np.power(r, k)
    angular = 1.0 - np.abs(cos_theta)
    potential = radial_factor * angular
    if k == 0.0:
        dA_dr = np.zeros_like(r)
    else:
        dA_dr = k * np.power(r, k - 1.0) * angular
    dA_dtheta = radial_factor * sin_theta * hemisphere_sign(cos_theta)
    return FieldData(potential, dA_dr, dA_dtheta)


FIELD_FUNCTIONS = {
    "radial": radial_field,
    "vertical": vertical_field,
    "dipole": dipole_field,
    "parabolic": parabolic_field,
}


# ==================== PART 2: Coordinate Transformations ====================

def cartesian_to_spherical(x, z):
    """
    Convert (x, z) plane coordinates to spherical coordinates (r, θ)
    r: distance from origin
    θ: angle from z-axis
    """
    r = np.hypot(x, z)  # r = sqrt(x² + z²)
    r_safe = np.where(r > 1e-12, r, 1e-12)
    cos_theta = np.clip(z / r_safe, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    return r, theta


def event_horizon_radius(spin_a):
    """
    Calculate the event horizon radius of a black hole
    spin_a=0: non-rotating black hole, radius = 2 (in gravitational units)
    spin_a→1: rapidly rotating black hole, radius → 1
    """
    return 1.0 + np.sqrt(max(1.0 - spin_a * spin_a, 0.0))


def compute_br_btheta(dA_dr, dA_dtheta):
    """
    Match the RIAF prescription: Br = dA/dθ, Bθ = -dA/dr.
    """

    Br = dA_dtheta 
    Btheta = -dA_dr 
    return Br, Btheta


def spherical_to_cartesian_poloidal(Br, Btheta, r, theta, xx, zz):
    """
    Convert (Br, Bθ) at φ=0/π into (Bx, Bz) on the x–z plane with y=0.
    """
    r_safe = np.where(r > SMALL, r, SMALL)
    sign_x = np.sign(xx)
    sign_x = np.where(xx == 0.0, 0.0, sign_x)
    abs_x_over_r = np.where(r_safe > 0.0, np.abs(xx) / r_safe, 0.0)
    z_over_r = np.where(r_safe > 0.0, zz / r_safe, 0.0)
    
    Bx = Br * (xx / r_safe) + Btheta * z_over_r * sign_x
    Bz = Br * z_over_r - Btheta * abs_x_over_r
    return Bx, Bz


def get_field_data(field_type, r, theta):
    if field_type not in FIELD_FUNCTIONS:
        raise ValueError(f"Unsupported field type: {field_type}")
    if field_type == "parabolic":
        return FIELD_FUNCTIONS[field_type](r, theta, k=0.75)
    return FIELD_FUNCTIONS[field_type](r, theta)


# ==================== PART 3: Visualization ====================

def plot_field_structure(field_type, extent=20.0, resolution=400, spin_a=0.0):
    """
    Main plotting function
    
    Parameters:
        field_type: One of "radial", "vertical", "dipole", "parabolic"
        extent: Plot domain size (in gravitational radii)
        resolution: Number of grid points
        spin_a: Black hole spin parameter (between 0 and 1)
    """
    
    # Step 1: Create the computational grid
    axis = np.linspace(-extent, extent, resolution)
    xx, zz = np.meshgrid(axis, axis)
    
    # Step 2: Convert to spherical coordinates
    r, theta = cartesian_to_spherical(xx, zz)
    
    # Step 3: Calculate magnetic field scalar potential + derivatives
    field_data = get_field_data(field_type, r, theta)
    scalar_potential = field_data.potential
    
    # Step 4: Mask the interior of the event horizon
    horizon_radius = event_horizon_radius(spin_a)
    distance = np.hypot(xx, zz)
    potential_masked = np.ma.masked_where(distance <= horizon_radius, scalar_potential)
    
    # Step 5: Plot equipotential lines (showing field strength)
    fig, ax = plt.subplots(figsize=(10, 10))
    
    max_value = np.nanmax(np.abs(potential_masked))
    if max_value > 1e-12:
        # Draw contour lines
        levels = np.linspace(-max_value, max_value, 25)
        ax.contour(
            xx,
            zz,
            potential_masked,
            levels=levels,
            colors="black",
            linewidths=0.8,
        )
    
    # Step 6: Draw the event horizon (black hole boundary)
    circle = plt.Circle((0, 0), horizon_radius, color='black', zorder=5)
    ax.add_patch(circle)

    # Step 7: Add poloidal magnetic field streamlines on the x–z plane
    Br, Btheta = compute_br_btheta(field_data.dA_dr, field_data.dA_dtheta)
    Bx, Bz = spherical_to_cartesian_poloidal(Br, Btheta, r, theta, xx, zz)
    field_mask = distance <= horizon_radius
    Bx_masked = np.ma.array(Bx, mask=field_mask)
    Bz_masked = np.ma.array(Bz, mask=field_mask)
    
    magnitude = np.nanmax(np.hypot(Bx_masked.filled(0.0), Bz_masked.filled(0.0)))
    if magnitude > 1e-12:
        ax.streamplot(
            xx,
            zz,
            Bx_masked,
            Bz_masked,
            color="tab:blue",
            density=1.2,
            linewidth=1.0,
            arrowsize=1.0,
            zorder=4,
        )
    
    # Step 8: Configure plot properties
    ax.set_aspect('equal')
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)
    ax.set_xlabel('x coordinate [gravitational radii]', fontsize=12)
    ax.set_ylabel('z coordinate [gravitational radii]', fontsize=12)
    ax.set_title(f'{field_type.capitalize()} Magnetic Field (spin a={spin_a:.2f})', fontsize=14)
    ax.grid(True, linestyle=':', alpha=0.3)
    
    plt.tight_layout()
    return fig


# ==================== PART 4: Usage Example ====================

if __name__ == "__main__":
    # Plot four different magnetic field configurations
    field_types = ["radial", "vertical", "dipole", "parabolic"]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    axes = axes.flatten()
    
    for idx, field_type in enumerate(field_types):
        print(f"Plotting {field_type} field...")
        
        # Set up parameters
        extent = 20.0
        resolution = 300
        spin_a = 0.0
        
        # Create grid
        axis = np.linspace(-extent, extent, resolution)
        xx, zz = np.meshgrid(axis, axis)
        r, theta = cartesian_to_spherical(xx, zz)
        
        # Calculate field data
        field_data = get_field_data(field_type, r, theta)
        scalar_potential = field_data.potential
        
        # Mask horizon
        horizon_radius = event_horizon_radius(spin_a)
        distance = np.hypot(xx, zz)
        potential_masked = np.ma.masked_where(distance <= horizon_radius, scalar_potential)
        
        # Plot on subplot
        ax = axes[idx]
        max_value = np.nanmax(np.abs(potential_masked))
        
        if max_value > 1e-12:
            levels = np.linspace(-max_value, max_value, 20)
            ax.contour(
                xx,
                zz,
                potential_masked,
                levels=levels,
                colors="black",
                linewidths=0.7,
            )
        
        circle = plt.Circle((0, 0), horizon_radius, color='black', zorder=5)
        ax.add_patch(circle)
        
        Br, Btheta = compute_br_btheta(field_data.dA_dr, field_data.dA_dtheta)
        Bx, Bz = spherical_to_cartesian_poloidal(Br, Btheta, r, theta, xx, zz)
        field_mask = distance <= horizon_radius
        Bx_masked = np.ma.array(Bx, mask=field_mask)
        Bz_masked = np.ma.array(Bz, mask=field_mask)
        magnitude = np.nanmax(np.hypot(Bx_masked.filled(0.0), Bz_masked.filled(0.0)))
        if magnitude > 1e-12:
            ax.streamplot(
                xx,
                zz,
                Bx_masked,
                Bz_masked,
                color="tab:blue",
                density=1.0,
                linewidth=0.9,
                arrowsize=0.8,
                zorder=4,
            )
        ax.set_aspect('equal')
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_xlabel('x [r_g]')
        ax.set_ylabel('z [r_g]')
        ax.set_title(f'{field_type.capitalize()} Field')
        ax.grid(True, linestyle=':', alpha=0.3)
    
    plt.suptitle('Four Magnetic Field Configurations Around Black Hole', fontsize=16)
    plt.tight_layout()
    plt.savefig('blackhole_magnetic_fields.png', dpi=150, bbox_inches='tight')
    print("Figure saved: blackhole_magnetic_fields.png")
    plt.show()

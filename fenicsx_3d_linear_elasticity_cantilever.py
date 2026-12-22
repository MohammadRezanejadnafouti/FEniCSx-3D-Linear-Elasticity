# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# FEniCSx: 3D linear elastic cantilever beam under self-weight         #
# First-order hexahedral elements and von Mises stress visualization   #
# Comparison with Euler-Bernoulli beam theory and displacement errors #
# Adapted from J. S. Dokken, The FEniCSx Tutorial: Linear Elasticity    #
# https://jsdokken.com/dolfinx-tutorial/v0.10/chapter2/linearelasticity_code.html
# Source license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
# Changes: geometry-dependent mesh sizing, beam-theory comparison,    #
# displacement error norms, and additional comparison plots.          #
# -------------------------------------------------------------------- #

from dolfinx import fem , mesh , io , default_scalar_type , plot
from dolfinx.fem.petsc import LinearProblem
import numpy as np
import ufl
from mpi4py import MPI

try:
    import pyvista
    pyvista.OFF_SCREEN = True
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False
    print("Warning: pyvista not available, visualization will be skipped")

# Data
L = 1
W = 0.2
mu = 1
rho = 1
delta = W/L
gamma = 0.4 * delta**2
lambda_ = 1.25
g = gamma

# Mesh and space
# choose a resolution parameter (elements per unit length) so that
# when geometry changes the mesh density follows automatically
# ensure minimum elements in cross-section for accuracy
min_elements_cross_section = 8  # increased to 8 for better accuracy
resolution = max(20, min_elements_cross_section / W)  # adaptive resolution
n_x = max(1, int(resolution * L))
# for a square cross section use the same resolution in y and z
n_y = max(1, int(resolution * W))
n_z = max(1, int(resolution * W))
domain = mesh.create_box(MPI.COMM_WORLD,
                         [np.array([0, 0, 0]), np.array([L, W, W])],
                         [n_x, n_y, n_z],
                         cell_type=mesh.CellType.hexahedron,)
V = fem.functionspace(domain, ("Lagrange", 1, (domain.geometry.dim,)))

# Boundary conditions
u_D = np.array([0,0,0],dtype=default_scalar_type)
tdim = domain.topology.dim
fdim = tdim - 1
boundary_facets = mesh.locate_entities_boundary(domain, fdim, 
                                                lambda x: np.isclose(x[0] , 0))
boundary_dofs = fem.locate_dofs_topological(V, fdim, boundary_facets)
bc = fem.dirichletbc(u_D, boundary_dofs, V)

# Traction and surface
Tr = fem.Constant(domain, default_scalar_type((0,0,0)))
ds = ufl.Measure('ds' , domain=domain)

# Variational formulation
def epsilon(u):
    return 0.5* (ufl.nabla_grad(u) + ufl.nabla_grad(u).T) # uf.sym(ufl.nabla_grad(u)

def sigma(u):
    return lambda_ * ufl.nabla_div(u) * ufl.Identity(len(u)) + 2 * mu * epsilon(u)

u = ufl.TrialFunction(V)
w = ufl.TestFunction(V)
f = fem.Constant(domain, default_scalar_type((0,0,-rho * g)))
a = ufl.inner(sigma(u),epsilon(w)) * ufl.dx
L_form = ufl.inner(w,f) * ufl.dx + ufl.inner(w,Tr) * ds

# Solve the linear variational problem
problem = LinearProblem(
    a,
    L_form,
    bcs=[bc],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="linear_elasticity",  
)
uh = problem.solve()

# Stress computation
s = sigma(uh) - 1/3 * ufl.tr(sigma(uh)) * ufl.Identity(len(uh))
Von_Mises = ufl.sqrt(3/2 * ufl.inner(s,s))
V_stress = fem.functionspace(domain, ('DG', 0))
expr_stress = fem.Expression(Von_Mises, V_stress.element.interpolation_points)
stress = fem.Function(V_stress)
stress.interpolate(expr_stress)

# Plot results
if HAS_PYVISTA:
    P = pyvista.Plotter()
    topology , cell_type , geometry = plot.vtk_mesh(V)
    grid = pyvista.UnstructuredGrid(topology , cell_type , geometry)

    # Displacement Visualization
    grid.point_data["u"] = uh.x.array.reshape((geometry.shape[0],3))
    actor_0 = P.add_mesh(grid, style="wireframe", color='k')
    warped =  grid.warp_by_vector('u', factor=1.5)
    actor_0 = P.add_mesh(warped, show_edges=True)
    P.show_axes()
    if not pyvista.OFF_SCREEN:
        P.show()
    else:
        figure_as_array = P.screenshot("deflection.png")
else:
    print("Skipping displacement visualization (pyvista not available)")

with io.XDMFFile(domain.comm, "deformation.xdmf", 'w') as xdmf:
    xdmf.write_mesh(domain)
    uh.name = "Deformation"
    xdmf.write_function(uh)
    
# Stress Visualization
if HAS_PYVISTA:
    warped =  grid.warp_by_vector('u', factor=1.5)
    warped.cell_data['Von Mises'] = stress.x.petsc_vec.array
    warped.set_active_scalars("Von Mises")
    P = pyvista.Plotter()
    P.add_mesh(warped)
    P.show_axes()
    if not pyvista.OFF_SCREEN:
        P.show()
    else:
        stress_figure = P.screenshot('stress.png')
else:
    print("Skipping stress visualization (pyvista not available)")
    
with io.XDMFFile(domain.comm, 'stress.xdmf', 'w') as xdmf:
    xdmf.write_mesh(domain)
    stress.name = 'Stress'
    xdmf.write_function(stress)

# Verification: Analytical Solution for Cantilever Beam under Self-Weight
# compare the numerical and analytical displacement fields over the
# entire domain, not just at the free tip
print("\n" + "="*60)
print("VERIFICATION: Analytical vs Numerical Solution (global)")
print("="*60)

# Analytical solution for cantilever beam under self-weight
# Using beam theory formulation
# Young's modulus from Lamé constants: E = mu(3*lambda + 2*mu)/(lambda + mu)
E = mu * (3 * lambda_ + 2 * mu) / (lambda_ + mu)
print(f"\nMaterial Properties:")
print(f"  Lamé lambda: {lambda_}")
print(f"  Shear modulus (mu): {mu}")
print(f"  Young's modulus (E): {E:.6f}")

# Geometry
A = W * W  # Cross-sectional area (W × W)
I_y = W * W**3 / 12  # Second moment of inertia about y-axis
print(f"\nGeometry:")
print(f"  Length (L): {L}")
print(f"  Width/Height (W): {W}")
print(f"  Cross-sectional area (A): {A:.6f}")
print(f"  Second moment of inertia (I_y): {I_y:.8e}")

# Load
q = rho * g * A  # Distributed load per unit length
print(f"\nLoading:")
print(f"  Density (rho): {rho}")
print(f"  Gravity (g): {g:.6f}")
print(f"  Load per unit length (q = rho*g*A): {q:.8e}")

# (no tip-specific comparison requested)  -- global data will be shown below
# w_analytical_variable and tip prints have been removed

# Analytical solution over the entire domain (z-component only)
# beam-theory formula for w(x) along the centre line
#   w(x) = - (q / (24 * E * I_y)) * x**2 * (6 * L**2 - 4 * L * x + x**2)
# where x = spatial coordinate in beam direction

def w_analytical_expr(x):
    return - (q / (24 * E * I_y)) * x[0]**2 * (6 * L**2 - 4 * L * x[0] + x[0]**2)

# Create analytical displacement function (only z-component)

u_analytical = fem.Function(V)
expr_analytical = fem.Expression(ufl.as_vector([0, 0, w_analytical_expr(ufl.SpatialCoordinate(domain))]),
                               V.element.interpolation_points)
u_analytical.interpolate(expr_analytical)

# Compute error norms for the z-component over the entire domain
uh_z = uh.sub(2).collapse()          # numerical z
u_analytical_z = u_analytical.sub(2).collapse()  # analytical z

# compute L2 norms of each field separately
norm_numerical_form = fem.form(ufl.inner(uh_z, uh_z) * ufl.dx)
norm_numerical = np.sqrt(fem.assemble_scalar(norm_numerical_form))

norm_analytical_form = fem.form(ufl.inner(u_analytical_z, u_analytical_z) * ufl.dx)
norm_analytical = np.sqrt(fem.assemble_scalar(norm_analytical_form))

# L2 error is the norm of the difference
error_L2_form = fem.form(ufl.inner(uh_z - u_analytical_z, uh_z - u_analytical_z) * ufl.dx)
error_L2 = np.sqrt(fem.assemble_scalar(error_L2_form))

# Linf error (approximate using dof values)
dof_diff = np.abs(uh_z.x.array - u_analytical_z.x.array)
error_Linf = np.max(dof_diff)

# no per-tip maxima needed; only global norms and errors are reported
max_numerical = None
max_analytical = None

print(f"\nComparison over entire domain (z-component):")
print(f"  L2 norm numerical:     {norm_numerical:.8e}")
print(f"  L2 norm analytical:    {norm_analytical:.8e}")
print(f"  L2 error (absolute):   {error_L2:.8e}")
print(f"  L_inf error (max nodal diff): {error_Linf:.8e}")

print("="*60 + "\n")

# plot numerical vs analytical and error in one figure
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    print("matplotlib not available, skipping comparison plot")

if plt is not None:
    # center line coordinates
    x_coords = V.tabulate_dof_coordinates()[:, 0]
    y_coords = V.tabulate_dof_coordinates()[:, 1]
    z_coords = V.tabulate_dof_coordinates()[:, 2]
    center_mask = np.isclose(y_coords, W/2, atol=1e-3) & np.isclose(z_coords, W/2, atol=1e-3)
    center_indices = np.where(center_mask)[0]

    fig, ax1 = plt.subplots(figsize=(8, 6))
    ax2 = ax1.twinx()
    
    if len(center_indices) > 0:
        x_center = x_coords[center_indices]
        uh_z_center = uh.x.array[center_indices * 3 + 2]
        u_analytical_z_center = u_analytical.x.array[center_indices * 3 + 2]
        sort_idx = np.argsort(x_center)
        x_center = x_center[sort_idx]
        uh_z_center = uh_z_center[sort_idx]
        u_analytical_z_center = u_analytical_z_center[sort_idx]
        
        ax1.plot(x_center, uh_z_center, 'b-', label='Numerical')
        ax1.plot(x_center, u_analytical_z_center, 'r--', label='Analytical')
        ax1.set_xlabel('x position')
        ax1.set_ylabel('z-displacement')
        ax1.legend(loc='upper left')
        ax1.grid(True)

        error_center = uh_z_center - u_analytical_z_center
        ax2.plot(x_center, error_center, 'k-', label='Error')
        ax2.set_ylabel('Error', color='k')
        ax2.tick_params(axis='y', labelcolor='k')
        ax2.legend(loc='upper right')

    plt.title('Numerical vs Analytical Displacement and Error')
    plt.tight_layout()
    plt.savefig('comparison_error.png', dpi=300, bbox_inches='tight')
    print("Saved comparison plot to comparison_error.png")

    # additional plots
    if len(center_indices) > 0:
        # absolute error vs displacement
        abs_err = np.abs(error_center)
        plt.figure(figsize=(6,4))
        plt.plot(uh_z_center, abs_err, 'o-', color='purple')
        plt.xlabel('Displacement (z-component)')
        plt.ylabel('Absolute error')
        plt.title('Displacement vs Absolute Error (center line)')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('disp_vs_abs_error.png', dpi=300, bbox_inches='tight')
        print("Saved displacement vs absolute error plot to disp_vs_abs_error.png")



        # simple scale plot showing numeric and analytic together
        plt.figure(figsize=(6,4))
        plt.plot(x_center, uh_z_center, 'b-', label='Numerical')
        plt.plot(x_center, u_analytical_z_center, 'r--', label='Analytical')
        plt.xlabel('x position')
        plt.ylabel('Displacement (z)')
        plt.title('Numeric vs Analytical (scale plot)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('scale_plot.png', dpi=300, bbox_inches='tight')
        print("Saved scale plot to scale_plot.png")


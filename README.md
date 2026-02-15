# Physics-Informed Thermal Convection Simulation

This project is a real-time 2D simulation of **buoyant smoke convection**, based on the incompressible Navier-Stokes equations with numerical methods commonly used in computational fluid dynamics.

## Physics Model

The solver combines:

- Incompressible flow with pressure projection (`div(u)=0`)
- Semi-Lagrangian advection for velocity, smoke density, and temperature fields
- Diffusion (viscosity + scalar diffusion)
- Buoyancy force from hot fluid rising through cooler surroundings
- Vorticity confinement to recover small-scale rotational structures damped by advection

This setup reproduces realistic plume behavior: rising hot columns, roll-up vortices, shear mixing, and turbulent-like eddies.

## Numerical Pipeline Per Step

1. Add external sources/forces
2. Diffuse velocity
3. Project velocity to make flow divergence-free
4. Advect velocity
5. Project again
6. Apply buoyancy and vorticity confinement
7. Project again
8. Diffuse + advect smoke and temperature
9. Apply scalar decay

## Run

Open `index.html` in a browser.

For reliable module loading, run a local static server in this folder:

```powershell
python -m http.server 8000
```

Then open `http://localhost:8000`.

## Interaction

- Drag on the canvas to inject smoke, heat, and momentum.
- Use the control panel to tune viscosity, buoyancy, vorticity, and solver iterations.
- `Ignite Burst` adds a high-energy pulse.
- `Pause` / `Reset` control execution.

## Files

- `index.html`: UI shell and controls
- `styles.css`: layout and visual design
- `app.js`: fluid solver, emitters, interaction, and rendering

## Attribution
Initial simulation implementation was created with AI assistance from OpenAI Codex (GPT-5) on February 15, 2026.
Human direction, review, and final approval by NSDK.


"""
Academic Implementation of Meta-Heuristic Algorithms for Hyperparameter Optimization
(Particle Swarm Optimization & Grey Wolf Optimizer)

Written in pure Python/NumPy for academic reproducibility without complex black-box dependencies.
Algorithms operate on a normalized [0, 1] search space internally, mapped to actual HPs dynamically.
"""

import numpy as np

class BaseOptimizer:
    def __init__(self, objective_function, dim, population_size, iterations, bounds=(0.0, 1.0)):
        self.obj_func = objective_function
        self.dim = dim
        self.n_pop = population_size
        self.n_iter = iterations
        self.bounds = bounds
        self.convergence_curve = []
        self.best_score = -np.inf  # Maximization problem
        self.best_pos = None

class PSO(BaseOptimizer):
    def __init__(self, objective_function, dim, population_size, iterations, 
                 w=0.729, c1=1.49445, c2=1.49445):
        """
        Standard Particle Swarm Optimization.
        w: Inertia weight (preserves previous velocity)
        c1: Cognitive parameter (attraction to personal best)
        c2: Social parameter (attraction to global best)
        """
        super().__init__(objective_function, dim, population_size, iterations)
        self.w = w
        self.c1 = c1
        self.c2 = c2

    def optimize(self):
        # Initialize swarm
        positions = np.random.uniform(self.bounds[0], self.bounds[1], (self.n_pop, self.dim))
        velocities = np.zeros((self.n_pop, self.dim))
        
        personal_best_positions = np.copy(positions)
        personal_best_scores = np.full(self.n_pop, -np.inf)
        
        for iteration in range(self.n_iter):
            for i in range(self.n_pop):
                # Evaluate fitness
                score = self.obj_func(positions[i])
                
                # Update Personal Best
                if score > personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best_positions[i] = positions[i].copy()
                
                # Update Global Best
                if score > self.best_score:
                    self.best_score = score
                    self.best_pos = positions[i].copy()
            
            # Record convergence
            self.convergence_curve.append(self.best_score)
            print(f"  [PSO] Iteration {iteration+1}/{self.n_iter} - Best AUC: {self.best_score:.4f}")
            
            # Update Swarm Kinematics
            for i in range(self.n_pop):
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)
                
                # Velocity update
                vel_cognitive = self.c1 * r1 * (personal_best_positions[i] - positions[i])
                vel_social = self.c2 * r2 * (self.best_pos - positions[i])
                velocities[i] = self.w * velocities[i] + vel_cognitive + vel_social
                
                # Position update
                positions[i] = positions[i] + velocities[i]
                
                # Boundary reflection
                positions[i] = np.clip(positions[i], self.bounds[0], self.bounds[1])
                
        return self.best_pos, self.best_score, self.convergence_curve


class GWO(BaseOptimizer):
    def __init__(self, objective_function, dim, population_size, iterations):
        """
        Grey Wolf Optimizer.
        Mimics leadership hierarchy: Alpha (best), Beta (2nd best), Delta (3rd best), Omega (rest).
        """
        super().__init__(objective_function, dim, population_size, iterations)

    def optimize(self):
        # Initialize pack
        positions = np.random.uniform(self.bounds[0], self.bounds[1], (self.n_pop, self.dim))
        
        # Alpha, Beta, Delta wolves (top 3)
        alpha_pos, alpha_score = np.zeros(self.dim), -np.inf
        beta_pos, beta_score = np.zeros(self.dim), -np.inf
        delta_pos, delta_score = np.zeros(self.dim), -np.inf
        
        for iteration in range(self.n_iter):
            # Evaluate all wolves
            for i in range(self.n_pop):
                # Boundary enforcement
                positions[i] = np.clip(positions[i], self.bounds[0], self.bounds[1])
                
                score = self.obj_func(positions[i])
                
                # Update Alpha, Beta, Delta (Maximisation)
                if score > alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = score, positions[i].copy()
                elif score > beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = score, positions[i].copy()
                elif score > delta_score:
                    delta_score, delta_pos = score, positions[i].copy()
            
            self.best_score = alpha_score
            self.best_pos = alpha_pos
            self.convergence_curve.append(self.best_score)
            print(f"  [GWO] Iteration {iteration+1}/{self.n_iter} - Alpha AUC: {self.best_score:.4f}")
            
            # Linear decrease factor 'a' from 2 to 0
            a = 2 - iteration * (2 / self.n_iter)
            
            # Update pack positions
            for i in range(self.n_pop):
                for j in range(self.dim):
                    # Alpha influence
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                    X1 = alpha_pos[j] - A1 * D_alpha
                    
                    # Beta influence
                    r1, r2 = np.random.rand(), np.random.rand()
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2
                    D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                    X2 = beta_pos[j] - A2 * D_beta
                    
                    # Delta influence
                    r1, r2 = np.random.rand(), np.random.rand()
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2
                    D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                    X3 = delta_pos[j] - A3 * D_delta
                    
                    # Average movement
                    positions[i, j] = (X1 + X2 + X3) / 3.0

        return self.best_pos, self.best_score, self.convergence_curve

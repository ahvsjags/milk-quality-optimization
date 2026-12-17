import math, numpy as np
from typing import Callable
OptimizationInputError=ValueError
ALGORITHMS=("PSO","SA","AFSA")
def _evaluate_population(objective: Callable[[np.ndarray], float], population: np.ndarray) -> np.ndarray:
    return np.asarray([objective(np.clip(candidate, 0.0, 1.0)) for candidate in population], dtype=float)


def _history_append(history: list[float], scores: np.ndarray) -> None:
    best = float(np.max(scores))
    history.append(max(best, history[-1]) if history else best)


def optimize_continuous(
    algorithm: str,
    objective: Callable[[np.ndarray], float],
    dimensions: int,
    iterations: int,
    population_size: int,
    seed: int,
) -> tuple[np.ndarray, float, list[float]]:
    """Maximize an objective over a unit hypercube using the selected algorithm."""
    if algorithm not in ALGORITHMS:
        raise OptimizationInputError(f"未知启发式算法：{algorithm}")
    rng = np.random.default_rng(seed)
    raw_objective = objective
    global_best_vector: np.ndarray | None = None
    global_best_score = -math.inf

    def tracked_objective(candidate: np.ndarray) -> float:
        nonlocal global_best_vector, global_best_score
        clipped = np.clip(candidate, 0.0, 1.0)
        score = float(raw_objective(clipped))
        if score > global_best_score:
            global_best_score = score
            global_best_vector = clipped.copy()
        return score

    objective = tracked_objective
    n = max(population_size, 6)
    population = rng.random((n, dimensions))
    scores = _evaluate_population(objective, population)
    history: list[float] = []
    _history_append(history, scores)

    if algorithm == "PSO":
        velocity = np.zeros_like(population)
        personal = population.copy()
        personal_scores = scores.copy()
        for _ in range(iterations):
            leader = personal[np.argmax(personal_scores)]
            velocity = 0.65 * velocity + 1.6 * rng.random(population.shape) * (personal - population) + 1.6 * rng.random(population.shape) * (leader - population)
            population = np.clip(population + velocity, 0, 1)
            scores = _evaluate_population(objective, population)
            improved = scores > personal_scores
            personal[improved], personal_scores[improved] = population[improved], scores[improved]
            _history_append(history, personal_scores)
        population, scores = personal, personal_scores

    elif algorithm == "SA":
        current = population[np.argmax(scores)].copy()
        current_score = float(np.max(scores))
        best, best_score = current.copy(), current_score
        for iteration in range(iterations):
            temperature = max(0.03, 1.0 - iteration / max(iterations, 1))
            candidates = np.clip(current + rng.normal(0, 0.25 * temperature, size=(n, dimensions)), 0, 1)
            candidate_scores = _evaluate_population(objective, candidates)
            for candidate, score in zip(candidates, candidate_scores):
                if score > current_score or rng.random() < math.exp(min(0.0, (score - current_score) / temperature)):
                    current, current_score = candidate.copy(), float(score)
                if current_score > best_score:
                    best, best_score = current.copy(), current_score
            history.append(max(history[-1], best_score))
        assert global_best_vector is not None
        return global_best_vector, global_best_score, history

    elif algorithm == "AFSA":
        for iteration in range(iterations):
            leader = population[np.argmax(scores)]
            visual = 0.35 * (1 - 0.6 * iteration / max(iterations, 1))
            candidates = np.clip(population + rng.random((n, 1)) * (leader - population) + rng.normal(0, visual, population.shape), 0, 1)
            candidate_scores = _evaluate_population(objective, candidates)
            improved = candidate_scores > scores
            population[improved], scores[improved] = candidates[improved], candidate_scores[improved]
            _history_append(history, scores)

    return global_best_vector, global_best_score, history

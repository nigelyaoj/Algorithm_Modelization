from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TrainingFunctionSpec:
    function_id: int
    name: str
    lower: float
    upper: float
    omega_lower: float
    omega_upper: float


TRAINING_FUNCTIONS = {
    1: TrainingFunctionSpec(1, "shifted_l1", -10.0, 10.0, -10.0, 10.0),
    2: TrainingFunctionSpec(2, "shifted_coupled_l1", -10.0, 10.0, -10.0, 10.0),
    3: TrainingFunctionSpec(3, "shifted_sphere", -100.0, 100.0, -50.0, 50.0),
    4: TrainingFunctionSpec(4, "shifted_linf", -100.0, 100.0, -50.0, 50.0),
    5: TrainingFunctionSpec(5, "shifted_rosenbrock", -100.0, 100.0, -50.0, 50.0),
    6: TrainingFunctionSpec(6, "shifted_griewank", -600.0, 600.0, -300.0, 300.0),
    7: TrainingFunctionSpec(7, "shifted_rastrigin", -5.0, 5.0, -2.5, 2.5),
    8: TrainingFunctionSpec(8, "shifted_ackley", -32.0, 32.0, -16.0, 16.0),
}


def evaluate_training_functions(chromosomes, function_ids, omega):

    if chromosomes.ndim != 3:
        raise ValueError("chromosomes must have shape (batch, population, dim)")
    if function_ids.shape != (chromosomes.shape[0],):
        raise ValueError("function_ids must have shape (batch,)")
    if function_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("function_ids must use an integer dtype")
    if omega.shape != (chromosomes.shape[0], chromosomes.shape[2]):
        raise ValueError("omega must have shape (batch, dim)")
    if function_ids.device != chromosomes.device or omega.device != chromosomes.device:
        raise ValueError("chromosomes, function_ids, and omega must be on one device")
    if omega.dtype != chromosomes.dtype:
        raise ValueError("chromosomes and omega must have the same dtype")

    z = chromosomes - omega[:, None, :]
    values = torch.empty(chromosomes.shape[:2], dtype=chromosomes.dtype, device=chromosomes.device)
    for function_id in torch.unique(function_ids).tolist():
        if function_id not in TRAINING_FUNCTIONS:
            raise ValueError("unknown training function TF%d" % function_id)
        mask = function_ids == function_id
        selected = z[mask]
        if function_id == 1:
            result = selected.abs().sum(dim=-1)
        elif function_id == 2:
            adjacent = (selected[..., :-1] + selected[..., 1:]).abs().sum(dim=-1)
            result = adjacent + selected.abs().sum(dim=-1)
        elif function_id == 3:
            result = selected.square().sum(dim=-1)
        elif function_id == 4:
            result = selected.abs().amax(dim=-1)
        elif function_id == 5:
            result = (
                100.0 * (selected[..., :-1].square() - selected[..., 1:]).square()
                + (selected[..., :-1] - 1.0).square()
            ).sum(dim=-1)
        elif function_id == 6:
            coordinate = torch.arange(
                1,
                selected.shape[-1] + 1,
                dtype=selected.dtype,
                device=selected.device,
            )
            result = selected.square().sum(dim=-1) / 4000.0
            result = result - torch.cos(selected / coordinate.sqrt()).prod(dim=-1) + 1.0
        elif function_id == 7:
            result = (selected.square() - 10.0 * torch.cos(2.0 * torch.pi * selected) + 10.0).sum(
                dim=-1
            )
        elif function_id == 8:
            root_mean_square = selected.norm(dim=-1) / (selected.shape[-1] ** 0.5)
            mean_cosine = torch.cos(2.0 * torch.pi * selected).mean(dim=-1)
            result = (
                -20.0 * torch.exp(-0.2 * root_mean_square) - torch.exp(mean_cosine) + 20.0 + torch.e
            )
        values[mask] = result
    return values


def optimal_chromosomes(function_ids, omega, population_size=1):

    optimum = omega.clone()
    optimum[function_ids == 5] += 1.0
    return optimum[:, None, :].expand(-1, population_size, -1).clone()


class MetaTrainingProblem:
    def __init__(self, function_ids, omega, lower, upper):
        self.useRepaire = False
        self.function_ids = function_ids
        self.omega = omega
        self.lower_bounds = lower
        self.upper_bounds = upper
        self.lower = lower[:, None, None]
        self.upper = upper[:, None, None]

    @property
    def optimum(self):
        return torch.zeros(len(self.function_ids), dtype=self.omega.dtype, device=self.omega.device)

    def repair(self, chromosomes):
        return torch.maximum(torch.minimum(chromosomes, self.upper), self.lower)

    def repaire(self, chromosomes):
        return self.repair(chromosomes)

    def calfitness(self, chromosomes):
        repaired = self.repair(chromosomes)
        fitness = evaluate_training_functions(repaired, self.function_ids, self.omega).unsqueeze(-1)
        return torch.cat((fitness, repaired), dim=-1), fitness


def sample_task_batch(function_ids, tasks_per_function, dim, device):

    function_ids = tuple(function_ids)
    if not function_ids:
        raise ValueError("function_ids must not be empty")
    if any(fid not in TRAINING_FUNCTIONS for fid in function_ids):
        raise ValueError("function_ids must be selected from TF1--TF8")
    if tasks_per_function < 1:
        raise ValueError("tasks_per_function must be positive")
    if dim < 2:
        raise ValueError("dim must be at least 2 for TF2 and TF5")

    ids = torch.tensor(
        [fid for fid in function_ids for _ in range(tasks_per_function)],
        dtype=torch.long,
        device=device,
    )
    ids = ids[torch.randperm(len(ids), device=device)]
    specs = [TRAINING_FUNCTIONS[int(fid)] for fid in ids.tolist()]
    lower = torch.tensor([spec.lower for spec in specs], dtype=torch.float32, device=device)
    upper = torch.tensor([spec.upper for spec in specs], dtype=torch.float32, device=device)
    omega_lower = torch.tensor(
        [spec.omega_lower for spec in specs], dtype=torch.float32, device=device
    )
    omega_upper = torch.tensor(
        [spec.omega_upper for spec in specs], dtype=torch.float32, device=device
    )
    omega = (
        omega_lower[:, None]
        + torch.rand(len(ids), dim, device=device) * (omega_upper - omega_lower)[:, None]
    )
    return ids, omega, lower, upper


def sample_initial_population(lower, upper, popsize, dim):

    if lower.ndim != 1 or upper.shape != lower.shape:
        raise ValueError("lower and upper must be one-dimensional tensors of equal size")
    if torch.any(lower >= upper):
        raise ValueError("every lower bound must be smaller than its upper bound")
    if popsize < 1 or dim < 1:
        raise ValueError("popsize and dim must be positive")
    return (
        lower[:, None, None]
        + torch.rand(len(lower), popsize, dim, device=lower.device) * (upper - lower)[:, None, None]
    )

"""Enforce the evaluation allocation on each Harbor Daytona creation request."""

from math import ceil

from harbor.environments.daytona.environment import DaytonaEnvironment

from daytona_capacity import TRIAL_RESERVATION


class QuotaCheckedDaytonaEnvironment(DaytonaEnvironment):
    async def _create_sandbox(self, params, daytona=None):
        resources = getattr(params, "resources", None)
        if resources is None or getattr(resources, "gpu", 0):
            raise ValueError("The evaluation requires a CPU Daytona sandbox with explicit resources")
        if self._effective_memory_mb is not None:
            resources.memory = ceil(self._effective_memory_mb / 1024)
        for name, maximum in TRIAL_RESERVATION.items():
            requested = getattr(resources, name, None)
            if (requested is not None and not 0 < requested <= maximum) or (name == "disk" and requested != maximum):
                raise ValueError(
                    f"Daytona trial {self.environment_name} requests {name}={requested}; "
                    f"the evaluation allocation is {maximum}. Check the benchmark's resource requirements."
                )
        await super()._create_sandbox(params, daytona=daytona)
